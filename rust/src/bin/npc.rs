use npcrs::error::Result;
use npcsh::{
    agent_turn, exec_jinx_file, exec_npc_file, find_team_dir, init_team, resolve_team_layout,
};
use std::path::PathBuf;

fn server_url() -> String {
    // Share the helper with `npcsh` so NPCSH_SERVER_PORT is honored here too.
    // This used to hardcode 5237, which left `npc` talking to a stale backend
    // whenever the port had been changed.
    npcsh::server_url()
}

fn resolve_agent_tool(name: &str) -> Option<&'static str> {
    match name.to_lowercase().as_str() {
        "claude" | "claude-code" => Some("claude"),
        "codex" => Some("codex"),
        "gemini" => Some("gemini"),
        "opencode" => Some("opencode"),
        "aider" => Some("aider"),
        "amp" => Some("amp"),
        _ => None,
    }
}

#[derive(Default)]
struct CliOptions {
    positional: Vec<String>,
    model: Option<String>,
    provider: Option<String>,
    npc: Option<String>,
    capture: bool,
}

fn take_value(args: &[String], index: &mut usize, flag: &str) -> Result<String> {
    *index += 1;
    args.get(*index)
        .cloned()
        .ok_or_else(|| npcrs::NpcError::Other(format!("Missing value for {flag}")))
}

fn parse_cli_options(args: &[String]) -> Result<CliOptions> {
    let mut options = CliOptions::default();
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        match arg {
            "-m" | "--model" => options.model = Some(take_value(args, &mut index, arg)?),
            "-pr" | "--provider" => options.provider = Some(take_value(args, &mut index, arg)?),
            "-n" | "--npc" => options.npc = Some(take_value(args, &mut index, arg)?),
            // Team resolution happens in find_team_dir(); keep the flag out of the prompt.
            "--team" => {
                let _ = take_value(args, &mut index, arg)?;
            }
            "--capture" => options.capture = true,
            _ => options.positional.push(args[index].clone()),
        }
        index += 1;
    }
    Ok(options)
}

fn resolve_agent_jinx(tool: &str) -> Option<String> {
    let name = format!("{}.jinx", tool);
    let team_dir = find_team_dir();
    let global_team = shellexpand::tilde("~/.npcsh/npc_team").to_string();

    for base in [team_dir, global_team] {
        let jinxes_dir = PathBuf::from(&base).join("jinxes");
        if !jinxes_dir.is_dir() {
            continue;
        }
        for sub in ["", "lib", "lib/agents", "usr", "sys", "etc", "skills"] {
            let candidate = jinxes_dir.join(sub).join(&name);
            if candidate.is_file() {
                return Some(candidate.to_string_lossy().to_string());
            }
        }
    }
    None
}

#[tokio::main]
async fn main() -> Result<()> {
    let _ = dotenvy::dotenv();
    resolve_team_layout();

    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--version" || a == "-v") {
        println!("npc {}", env!("NPCSH_VERSION"));
        return Ok(());
    }
    // npc mcp-server [team] [--npc name] — stdio MCP server for agent coders
    if args.len() > 1 && args[1] == "mcp-server" {
        let mut team_path: Option<String> = None;
        let mut npc_name: Option<String> = None;
        let mut i = 2;
        while i < args.len() {
            match args[i].as_str() {
                "--npc" => {
                    npc_name = args.get(i + 1).cloned();
                    i += 2;
                }
                _ => {
                    if team_path.is_none() && !args[i].starts_with("--") {
                        team_path = Some(args[i].clone());
                    }
                    i += 1;
                }
            }
        }
        let tp = team_path.unwrap_or_else(find_team_dir);
        let mut server = npcsh::mcp_server::McpServer::load(&tp, npc_name.as_deref())?;
        return server.run_stdio().await;
    }

    // npc <agent-coder> [args...] — e.g. npc claude, npc codex --npc corca
    if let Some(first) = args.get(1)
        && npcsh::agent_coders::is_agent_coder(first)
    {
        let extra: Vec<String> = args[2..].to_vec();
        let (npc_name, extra): (Option<String>, Vec<String>) = {
            if let Some(pos) = extra.iter().position(|a| a == "--npc") {
                let npc = extra.get(pos + 1).cloned();
                let mut rest = extra.clone();
                let _ = rest.splice(pos..=(pos + 1).min(rest.len() - 1), []);
                (npc, rest)
            } else {
                (None, extra)
            }
        };
        return npcsh::agent_coders::run_agent_coder(first, None, npc_name.as_deref(), &extra);
    }

    let options = parse_cli_options(&args[1..])?;
    let positional: Vec<&str> = options.positional.iter().map(String::as_str).collect();
    let override_model = options.model;
    let override_provider = options.provider;
    let override_npc = options.npc;

    if let Some(file) = positional.first() {
        if *file == "init" {
            let dir = positional.get(1).copied().unwrap_or(".");
            return init_team(dir);
        } else if file.ends_with(".jinx") {
            let jinx_args: Vec<&str> = positional[1..].to_vec();
            return exec_jinx_file(file, &jinx_args).await;
        } else if file.ends_with(".npc") {
            let client = reqwest::Client::new();
            return exec_npc_file(
                file,
                positional.get(1).copied(),
                &client,
                &server_url(),
                override_model.as_deref(),
                override_provider.as_deref(),
            )
            .await;
        } else if let Some(tool) = resolve_agent_tool(file) {
            let jinx_path = resolve_agent_jinx(tool).unwrap_or_else(|| {
                eprintln!(
                    "No {} launcher jinx found. Install it in your team jinxes directory or run `npc init`.",
                    tool
                );
                std::process::exit(1);
            });

            let mut jinx_args: Vec<String> = Vec::new();
            if let Some(npc) = &override_npc {
                jinx_args.push(format!("npc_name={}", npc));
            }

            let mut extra: Vec<&str> = positional[1..].to_vec();
            if extra.first() == Some(&"--") {
                extra.remove(0);
            }
            if !extra.is_empty() {
                jinx_args.push(format!("extra_args={}", extra.join(" ")));
            }

            let jinx_arg_refs: Vec<&str> = jinx_args.iter().map(|s| s.as_str()).collect();
            return exec_jinx_file(&jinx_path, &jinx_arg_refs).await;
        } else {
            let prompt = positional.join(" ");
            if prompt.is_empty() {
                eprintln!(
                    "Usage: npc <prompt> [-n NPC] [-m MODEL] [-pr PROVIDER] [--team DIR] [--capture]"
                );
                eprintln!("       npc <file.npc|file.jinx|init> [args...]");
                eprintln!("       npc <agent> [-n NPC] [-- <tool args>]");
                eprintln!("       agents: claude, codex, gemini, opencode, aider, amp");
                std::process::exit(1);
            }
            // Use the same refactored one-shot agent loop that `npcsh -c` uses so
            // jinxes, tool calls, and the full kernel context behave identically.
            return agent_turn::run_command(
                &prompt,
                override_npc.as_deref(),
                override_model.as_deref(),
                override_provider.as_deref(),
                options.capture,
            )
            .await;
        }
    }

    eprintln!("Usage: npc <prompt> [-n NPC] [-m MODEL] [-pr PROVIDER] [--team DIR] [--capture]");
    eprintln!("       npc <file.npc|file.jinx|init> [args...]");
    eprintln!("       npc <agent> [-n NPC] [-- <tool args>]");
    eprintln!("       agents: claude, codex, gemini, opencode, aider, amp");
    std::process::exit(1);
}

#[cfg(test)]
mod tests {
    use super::parse_cli_options;

    fn args(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| value.to_string()).collect()
    }

    #[test]
    fn team_and_npc_flags_do_not_leak_into_the_task() {
        let options = parse_cli_options(&args(&[
            "--team",
            "/tmp/example team",
            "-n",
            "corca",
            "fix the parser",
        ]))
        .unwrap();
        assert_eq!(options.positional, vec!["fix the parser"]);
        assert_eq!(options.npc.as_deref(), Some("corca"));
        assert!(!options.capture);
    }

    #[test]
    fn supports_model_and_provider_flags_in_any_position() {
        let options = parse_cli_options(&args(&[
            "explain this",
            "--model",
            "test-model",
            "-pr",
            "test-provider",
        ]))
        .unwrap();
        assert_eq!(options.positional, vec!["explain this"]);
        assert_eq!(options.model.as_deref(), Some("test-model"));
        assert_eq!(options.provider.as_deref(), Some("test-provider"));
    }

    #[test]
    fn capture_mode_is_explicit() {
        let options = parse_cli_options(&args(&["-n", "corca", "--capture", "task"])).unwrap();
        assert!(options.capture);
        assert_eq!(options.positional, vec!["task"]);
    }

    #[test]
    fn missing_flag_values_are_errors() {
        assert!(parse_cli_options(&args(&["hello", "--team"])).is_err());
        assert!(parse_cli_options(&args(&["hello", "-n"])).is_err());
    }
}
