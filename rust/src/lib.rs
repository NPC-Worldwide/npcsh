pub mod agent_coders;
pub mod agent_turn;
pub mod cli_providers;
pub mod cron;
pub mod ctrl_r;
pub mod daemon;
pub mod db_migrations;
pub mod live_persist;
pub mod loop_runner;
pub mod markdown;
pub mod mcp_server;
pub mod server;
pub mod stream_client;
pub mod team_sync;

use npcrs::error::Result;
use npcrs::kernel::Kernel;
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::process::Command;
use std::sync::OnceLock;

const PREF_FILE: &str = ".NPCSH_PREFERRED_TEAM_NAME";
const AGENTS_TEAM_DIR: &str = ".npcsh_team";

static RESOLVED_TEAM_DIR: OnceLock<String> = OnceLock::new();

/// Port the npcpy backend listens on (default 5237).
pub fn server_port() -> String {
    std::env::var("NPCSH_SERVER_PORT").unwrap_or_else(|_| "5237".to_string())
}

/// Host the npcpy backend binds to (default 127.0.0.1).
pub fn server_host() -> String {
    std::env::var("NPCSH_SERVER_HOST").unwrap_or_else(|_| "127.0.0.1".to_string())
}

/// Base URL of the npcpy backend.
///
/// `NPCSH_SERVER_URL` wins when set. Otherwise the URL is derived from
/// `NPCSH_SERVER_HOST`/`NPCSH_SERVER_PORT`, so changing the port cannot leave
/// the client pointing at the old one.
pub fn server_url() -> String {
    if let Ok(url) = std::env::var("NPCSH_SERVER_URL") {
        if !url.trim().is_empty() {
            return url;
        }
    }
    format!("http://{}:{}", server_host(), server_port())
}

pub fn set_resolved_team_dir(dir: String) -> std::result::Result<(), String> {
    RESOLVED_TEAM_DIR.set(dir)
}

/// Load process environment the same way for both `npcsh` and `npcshd`.
///
/// The daemon must resolve models, providers, and the server URL identically to
/// the shell, otherwise a loop started headless would use different settings
/// than one started from a prompt.
pub fn load_env() {
    let _ = dotenvy::dotenv();
    load_npcshrc();
    ensure_memory_pref();
}

pub fn load_npcshrc() {
    let rc_path = shellexpand::tilde("~/.npcshrc").to_string();
    let path = std::path::Path::new(&rc_path);
    if !path.exists() {
        return;
    }
    if let Ok(content) = std::fs::read_to_string(path) {
        for line in content.lines() {
            let line = line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let line = line.strip_prefix("export ").unwrap_or(line);
            if let Some((key, value)) = line.split_once('=') {
                let key = key.trim();
                let value = value.trim().trim_matches('"').trim_matches('\'');
                if std::env::var(key).is_err() {
                    // SAFETY: called during single-threaded startup before any
                    // worker threads read the environment.
                    unsafe { std::env::set_var(key, value) };
                }
            }
        }
    }
}

/// Default to enabling memory extraction when unset. Never prompts: the daemon
/// and non-interactive runs must not block on stdin.
pub fn ensure_memory_pref() {
    if std::env::var("NPCSH_MEMORY").is_ok() {
        return;
    }
    let interactive = io::stdin().is_terminal() && io::stderr().is_terminal();
    let value = if interactive {
        eprintln!("\x1b[36mMemory / knowledge extraction\x1b[0m");
        eprintln!("npcsh can automatically extract memories from your conversations.");
        eprintln!("You can change this later by editing NPCSH_MEMORY in ~/.npcshrc.");
        eprint!("Enable automatic memory extraction? [Y/n] ");
        let _ = io::stderr().flush();
        let mut answer = String::new();
        if io::stdin().read_line(&mut answer).is_err() {
            answer = "y".to_string();
        }
        match answer.trim().to_lowercase().as_str() {
            "" | "y" | "yes" | "true" | "1" | "on" => "1",
            _ => "0",
        }
    } else {
        "1"
    };
    // SAFETY: startup, before threads read the environment.
    unsafe { std::env::set_var("NPCSH_MEMORY", value) };
    // Persist the choice so the prompt is not shown again next start.
    let _ = append_npcshrc_line("NPCSH_MEMORY", value);
}

/// Append `export KEY=VALUE` to `~/.npcshrc`, creating it if needed.
pub fn append_npcshrc_line(key: &str, value: &str) -> std::io::Result<()> {
    let rc_path = shellexpand::tilde("~/.npcshrc").to_string();
    let path = std::path::Path::new(&rc_path);
    let mut content = String::new();
    if path.exists() {
        content = std::fs::read_to_string(path)?;
        if !content.ends_with('\n') {
            content.push('\n');
        }
    }
    content.push_str(&format!("export {}={}\n", key, value));
    std::fs::write(path, content)
}

pub fn real_user_home() -> Option<String> {
    // Do not trust the HOME environment variable: benchmark runners and other
    // wrappers isolate HOME to a throwaway directory. Use the OS user database
    // on Unix to get the real home directory, and fall back to HOME only on
    // platforms where that is unavailable.
    #[cfg(unix)]
    unsafe {
        let uid = libc::getuid();
        let pw = libc::getpwuid(uid);
        if !pw.is_null() {
            let home_ptr = (*pw).pw_dir;
            if !home_ptr.is_null() {
                let home = std::ffi::CStr::from_ptr(home_ptr)
                    .to_string_lossy()
                    .to_string();
                if !home.is_empty() {
                    return Some(home);
                }
            }
        }
    }
    std::env::var("HOME").ok().filter(|s| !s.is_empty())
}

pub fn load_registered_teams() -> Vec<(String, String)> {
    let path = std::env::var("NPCSH_TEAM_YAML")
        .map(PathBuf::from)
        .unwrap_or_else(|_| npcsh_home().join("teams.yaml"));

    let raw = match std::fs::read_to_string(&path) {
        Ok(r) => r,
        Err(_) => return Vec::new(),
    };
    let value: serde_yaml::Value = match serde_yaml::from_str(&raw) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };

    let mut out = Vec::new();
    if let Some(teams) = value.get("teams").and_then(|v| v.as_mapping()) {
        for (k, v) in teams {
            let name = k.as_str().unwrap_or_default().trim().to_string();
            if name.is_empty() {
                continue;
            }
            let path_str = v.as_str().unwrap_or_default().trim();
            if path_str.is_empty() {
                continue;
            }
            let expanded = expand_tilde(path_str).to_string_lossy().to_string();
            out.push((name, expanded));
        }
    }
    out
}

fn resolve_team_name_to_dir(name: &str, teams: &[(String, String)]) -> Option<String> {
    let needle = name.to_lowercase();
    teams
        .iter()
        .find(|(n, _)| n.to_lowercase() == needle)
        .map(|(_, p)| p.clone())
}

fn select_team_path(teams: &[(String, String)]) -> Option<String> {
    if teams.is_empty() {
        return None;
    }
    if teams.len() == 1 {
        return Some(teams[0].1.clone());
    }
    if !io::stdin().is_terminal() || !io::stderr().is_terminal() {
        return None;
    }

    let preview = teams
        .iter()
        .map(|(n, p)| format!("{}  —  {}", n, p))
        .collect::<Vec<_>>()
        .join("\n");

    if Command::new("sh")
        .arg("-c")
        .arg("command -v fzf")
        .output()
        .ok()?
        .status
        .success()
    {
        let mut child = Command::new("fzf")
            .args([
                "--height=~20",
                "--layout=reverse",
                "--header=Select team (↑↓ to navigate, Enter to select)",
            ])
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()
            .ok()?;

        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(preview.as_bytes());
        }

        if let Ok(output) = child.wait_with_output() {
            if output.status.success() {
                let selected = String::from_utf8_lossy(&output.stdout);
                let selected = selected.trim();
                if let Some(idx) = selected.find("  —") {
                    let name = selected[..idx].trim();
                    return resolve_team_name_to_dir(name, teams);
                }
            }
        }
    }

    eprintln!("\n  Registered teams\n");
    for (i, (name, path)) in teams.iter().enumerate() {
        eprintln!("  {}. {}  —  {}", i + 1, name, path);
    }
    eprintln!();
    loop {
        eprint!("  Select team [1-{}]: ", teams.len());
        let _ = io::Write::flush(&mut io::stderr());
        let mut buf = String::new();
        if io::stdin().read_line(&mut buf).is_err() {
            return None;
        }
        let choice = buf.trim();
        if choice.is_empty() {
            continue;
        }
        if let Ok(idx) = choice.parse::<usize>() {
            if let Some((_, path)) = teams.get(idx.saturating_sub(1)) {
                return Some(path.clone());
            }
        }
        if let Some(path) = resolve_team_name_to_dir(choice, teams) {
            return Some(path);
        }
        eprintln!("  Invalid choice.");
    }
}

pub fn find_team_dir() -> String {
    let registered = load_registered_teams();

    // An explicit CLI team is authoritative, including when a preference was
    // resolved before argument parsing. This matters for CLI subagent calls.
    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--team") {
        if let Some(val) = args.get(pos + 1) {
            let expanded = expand_tilde(val).to_string_lossy().to_string();
            if std::path::Path::new(&expanded).is_dir() {
                return expanded;
            }
            if let Some(dir) = resolve_team_name_to_dir(val, &registered) {
                return dir;
            }
            return val.clone();
        }
    }

    if let Some(resolved) = RESOLVED_TEAM_DIR.get() {
        return resolved.clone();
    }

    if std::path::Path::new("./npc_team").exists() {
        return "./npc_team".to_string();
    }

    let cwd = std::env::current_dir()
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|_| ".".to_string());
    let pref_path = std::path::Path::new(&cwd).join(PREF_FILE);
    if let Ok(pref) = std::fs::read_to_string(&pref_path) {
        let pref_name = pref.trim();
        if let Some(dir) = resolve_team_name_to_dir(pref_name, &registered) {
            return dir;
        }
    }

    if let Some(dir) = select_team_path(&registered) {
        return dir;
    }

    let home = real_user_home().unwrap_or_else(|| {
        // Last resort: use whatever HOME says, but this is the path that breaks
        // under benchmark isolation, so avoid it when possible.
        shellexpand::tilde("~").to_string()
    });
    let home_path = std::path::PathBuf::from(home);
    let team_dir = home_path.join(".npcsh").join("npc_team");
    if let Err(e) = team_sync::ensure_user_subteam(&home_path) {
        eprintln!("\x1b[31mFailed to set up user subteam: {}\x1b[0m", e);
    }
    if team_dir.exists() {
        return team_dir.to_string_lossy().to_string();
    }

    ".".to_string()
}

/// Return the npcsh home directory, preferring the real OS user home over $HOME.
pub fn npcsh_home() -> std::path::PathBuf {
    let home = real_user_home().unwrap_or_else(|| shellexpand::tilde("~").to_string());
    std::path::Path::new(&home).join(".npcsh")
}

/// Expand a leading `~` to the real OS user home directory.
pub fn expand_tilde(path: &str) -> std::path::PathBuf {
    if let Some(rest) = path.strip_prefix("~/") {
        npcsh_home().join(rest)
    } else if path == "~" {
        npcsh_home()
    } else {
        std::path::Path::new(path).to_path_buf()
    }
}

fn _env_bool(value: &str) -> Option<bool> {
    match value.trim().to_lowercase().as_str() {
        "1" | "true" | "yes" | "on" | "enable" => Some(true),
        "0" | "false" | "no" | "off" | "disable" => Some(false),
        _ => None,
    }
}

/// Whether memory/knowledge context injection is enabled.
///
/// Explicit `NPCSH_MEMORY=0/false/no/off` disables it; truthy values enable it;
/// when unset it defaults to auto (enabled when relevant jinxes + stores exist).
pub fn memory_context_enabled() -> bool {
    if let Ok(value) = std::env::var("NPCSH_MEMORY") {
        if value.is_empty() {
            return true;
        }
        if let Some(b) = _env_bool(&value) {
            return b;
        }
    }
    true
}

/// Read registered knowledge store scan roots from `~/.npcsh/kg_registry.yaml`.
pub fn read_kg_registry() -> Vec<String> {
    let path = npcsh_home().join("kg_registry.yaml");
    let raw = match std::fs::read_to_string(&path) {
        Ok(r) => r,
        Err(_) => return Vec::new(),
    };
    let value: serde_yaml::Value = match serde_yaml::from_str(&raw) {
        Ok(v) => v,
        Err(_) => return Vec::new(),
    };
    let mut out = Vec::new();
    if let Some(stores) = value.get("stores").and_then(|v| v.as_sequence()) {
        for s in stores {
            if let Some(p) = s.as_str() {
                out.push(expand_tilde(p).to_string_lossy().to_string());
            }
        }
    }
    out
}

/// Recursively scan `root` for directories containing `.knowledge.yaml`.
pub fn scan_for_knowledge_yamls(root: &str) -> Vec<String> {
    let root = expand_tilde(root);
    if !root.is_dir() {
        return Vec::new();
    }
    let mut found = Vec::new();
    let skip: std::collections::HashSet<&str> = [
        ".git",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        "dist",
        "build",
        "target",
        ".tox",
        ".pytest_cache",
    ]
    .iter()
    .copied()
    .collect();
    let mut stack = vec![root];
    while let Some(dir) = stack.pop() {
        let rd = match std::fs::read_dir(&dir) {
            Ok(rd) => rd,
            Err(_) => continue,
        };
        for entry in rd.flatten() {
            let meta = match entry.metadata() {
                Ok(m) => m,
                Err(_) => continue,
            };
            let name = entry.file_name();
            let name_str = name.to_string_lossy();
            if meta.is_dir() && !skip.contains(name_str.as_ref()) && !name_str.starts_with('.') {
                stack.push(entry.path());
            } else if meta.is_file() && name_str == ".knowledge.yaml" {
                let store_dir = entry
                    .path()
                    .parent()
                    .map(|p| p.to_string_lossy().to_string());
                if let Some(d) = store_dir {
                    if !found.contains(&d) {
                        found.push(d);
                    }
                }
                break;
            }
        }
    }
    found.sort();
    found
}

/// Summary of a discovered `.knowledge.yaml` store.
#[derive(Debug, Clone)]
pub struct KnowledgeStoreInfo {
    pub directory: String,
    pub memory_count: usize,
    pub knowledge_count: usize,
    pub concept_count: usize,
    pub link_count: usize,
}

impl KnowledgeStoreInfo {
    fn load(directory: &str) -> Option<Self> {
        let path = std::path::Path::new(directory).join(".knowledge.yaml");
        let raw = std::fs::read_to_string(&path).ok()?;
        let value: serde_yaml::Value = serde_yaml::from_str(&raw).ok()?;
        let seq_len = |key: &str| {
            value
                .get(key)
                .and_then(|v| v.as_sequence())
                .map(|s| s.len())
                .unwrap_or(0)
        };
        Some(Self {
            directory: directory.to_string(),
            memory_count: seq_len("memories"),
            knowledge_count: seq_len("knowledge"),
            concept_count: seq_len("concepts"),
            link_count: seq_len("links"),
        })
    }
}

/// Discover `.knowledge.yaml` stores from the global registry and cwd scan.
pub fn discover_knowledge_stores(_team_dir: &str) -> Vec<KnowledgeStoreInfo> {
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();

    // Scan any directory registered in the global kg registry.
    for c in read_kg_registry() {
        let p = std::path::Path::new(&c);
        if p.is_dir() {
            for found in scan_for_knowledge_yamls(&c) {
                if !seen.contains(&found) {
                    seen.insert(found.clone());
                }
            }
        }
    }

    // Always do a downstream scan of cwd as a fallback.
    if let Ok(cwd) = std::env::current_dir() {
        for found in scan_for_knowledge_yamls(&cwd.to_string_lossy()) {
            if !seen.contains(&found) {
                seen.insert(found.clone());
            }
        }
    }

    let mut out: Vec<KnowledgeStoreInfo> = seen
        .into_iter()
        .filter_map(|d| KnowledgeStoreInfo::load(&d))
        .collect();
    out.sort_by(|a, b| a.directory.cmp(&b.directory));
    out
}

/// Format a short memory/knowledge prompt appendix when relevant jinxes and stores exist.
pub fn format_memory_context(
    stores: &[KnowledgeStoreInfo],
    has_memory_jinx: bool,
    has_knowledge_jinx: bool,
) -> String {
    if stores.is_empty() || (!has_memory_jinx && !has_knowledge_jinx) {
        return String::new();
    }

    let mut lines: Vec<String> = Vec::new();
    lines.push(String::from(""));
    lines.push(String::from("## Available memory / knowledge stores"));

    if has_memory_jinx && has_knowledge_jinx {
        lines.push(String::from(
            "You have access to `memory` and `knowledge` tools backed by the `.knowledge.yaml` stores below.",
        ));
    } else if has_memory_jinx {
        lines.push(String::from(
            "You have access to a `memory` tool backed by the `.knowledge.yaml` stores below.",
        ));
    } else {
        lines.push(String::from(
            "You have access to a `knowledge` tool backed by the `.knowledge.yaml` stores below.",
        ));
    }

    lines.push(String::from("Use them only when recalling or recording project facts, links, or context is genuinely useful."));
    lines.push(String::from(""));
    lines.push(String::from("Stores:"));
    for s in stores {
        lines.push(format!(
            "- {} ({} memories, {} knowledge, {} concepts, {} links)",
            s.directory, s.memory_count, s.knowledge_count, s.concept_count, s.link_count
        ));
    }
    lines.push(String::from(""));

    if has_memory_jinx {
        lines.push(String::from(
            "`memory` actions: search, regex, read, create, update, delete, context. Default directory is the current working directory.",
        ));
    }
    if has_knowledge_jinx {
        lines.push(String::from(
            "`knowledge` actions: search, regex, read, create, update, delete. Default directory is the current working directory.",
        ));
    }

    lines.join("\n")
}

fn copy_dir(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
    std::fs::create_dir_all(dst)?;
    for entry in std::fs::read_dir(src)? {
        let entry = entry?;
        let path = entry.path();
        let dest = dst.join(entry.file_name());
        if path.is_dir() {
            copy_dir(&path, &dest)?;
        } else {
            std::fs::copy(&path, &dest)?;
        }
    }
    Ok(())
}

fn build_agents_team_dir(cwd: &std::path::Path) -> String {
    let team = cwd.join(AGENTS_TEAM_DIR);
    let _ = std::fs::remove_dir_all(&team);
    let _ = std::fs::create_dir_all(team.join("jinxes"));

    // Copy any .ctx file from the project root into the synthetic team dir.
    if let Ok(entries) = std::fs::read_dir(cwd) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("ctx") {
                let dest = team.join(path.file_name().unwrap_or_default());
                let _ = std::fs::copy(&path, &dest);
            }
        }
    }

    // Copy the jinxes directory from the project root if present.
    let jinxes_src = cwd.join("jinxes");
    if jinxes_src.is_dir() {
        let _ = copy_dir(&jinxes_src, &team.join("jinxes"));
    }

    team.to_string_lossy().to_string()
}

fn prompt_for_layout(cwd: &std::path::Path) -> Option<String> {
    use std::io;

    eprintln!(
        "Found both npc_team/ and agents.md/agents/ in {}.",
        cwd.display()
    );
    eprintln!("Which layout should npcsh use?");
    eprintln!("  1) npc_team");
    eprintln!("  2) agents");

    loop {
        eprint!("Enter 1 or 2: ");
        let _ = io::Write::flush(&mut io::stderr());
        let mut buf = String::new();
        if io::stdin().read_line(&mut buf).is_err() {
            return None;
        }
        match buf.trim() {
            "1" | "npc_team" => return Some("npc_team".to_string()),
            "2" | "agents" => return Some("agents".to_string()),
            _ => eprintln!("Invalid choice. Enter 1 or 2."),
        }
    }
}

#[doc(hidden)]
pub fn resolve_team_layout_at(cwd: &std::path::Path) -> Option<String> {
    let has_npc_team = cwd.join("npc_team").is_dir();
    let has_agents = cwd.join("agents.md").is_file() || cwd.join("agents").is_dir();

    let pref_path = cwd.join(PREF_FILE);
    let pref = if pref_path.exists() {
        std::fs::read_to_string(&pref_path)
            .ok()
            .map(|s| s.trim().to_lowercase())
    } else {
        None
    };

    let mode = match (has_npc_team, has_agents) {
        (true, false) => Some("npc_team".to_string()),
        (false, true) => Some("agents".to_string()),
        (true, true) => pref.clone().or_else(|| {
            if std::io::stdin().is_terminal() && std::io::stderr().is_terminal() {
                prompt_for_layout(cwd)
            } else {
                eprintln!(
                    "Warning: both npc_team/ and agents layout found; defaulting to npc_team. \
                     Set {} to choose.",
                    PREF_FILE
                );
                Some("npc_team".to_string())
            }
        }),
        (false, false) => None,
    };

    // If no project layout is present, the preference file may hold a registered
    // team name. Resolve it and cache the directory so find_team_dir() uses it.
    let mode = if let Some(m) = mode {
        Some(m)
    } else if let Some(p) = pref.as_deref() {
        if let Some(dir) = resolve_team_name_to_dir(p, &load_registered_teams()) {
            let abs = expand_tilde(&dir).to_string_lossy().to_string();
            RESOLVED_TEAM_DIR.set(abs.clone()).ok();
            return Some(abs);
        }
        None
    } else {
        None
    };

    let mode = mode?;

    // Persist the choice so the user is not asked again.
    if !pref_path.exists() {
        let _ = std::fs::write(&pref_path, &mode);
    }

    let team_dir = if mode == "agents" {
        build_agents_team_dir(cwd)
    } else {
        cwd.join("npc_team").to_string_lossy().to_string()
    };

    RESOLVED_TEAM_DIR.set(team_dir.clone()).ok();
    Some(team_dir)
}

/// Detect the project layout before booting the kernel.
///
/// If both `npc_team/` and `agents.md`/`agents/` exist, the user is prompted
/// (in interactive terminals) and the choice is saved in `.NPCSH_PREFERRED_TEAM_NAME`.
/// The resolved team directory is cached for `find_team_dir()` to use.
pub fn resolve_team_layout() -> Option<String> {
    let cwd = std::env::current_dir().ok()?;
    resolve_team_layout_at(&cwd)
}

pub async fn exec_jinx_file(jinx_file: &str, args: &[&str]) -> Result<()> {
    use npcrs::npc_compiler::{
        execute_jinx_with_npc, load_jinx_from_file, load_team_from_directory,
    };

    let jinx = load_jinx_from_file(jinx_file)?;

    let mut input_values = std::collections::HashMap::new();
    let mut positional_idx = 0;

    for arg in args {
        if let Some((k, v)) = arg.split_once('=') {
            input_values.insert(k.to_string(), v.to_string());
        } else if let Some(input) = jinx.inputs.get(positional_idx) {
            input_values.insert(input.name.clone(), arg.to_string());
            positional_idx += 1;
        }
    }

    // Use the same explicit --team / saved preference resolution as agent calls.
    let team_dir = find_team_dir();
    let team = load_team_from_directory(&team_dir)?;
    let available_jinxes = team.jinxes.clone();

    let npc = if let Some(mut lead) = team.lead_npc().cloned() {
        lead.team = Some(Box::new(team.clone()));
        Some(lead)
    } else {
        None
    };

    let result =
        execute_jinx_with_npc(&jinx, &input_values, &available_jinxes, npc.as_ref(), None).await?;

    if !result.output.is_empty() {
        println!("{}", result.output);
    }

    if !result.success {
        if let Some(err) = result.error {
            eprintln!("Error: {}", err);
        }
        std::process::exit(1);
    }

    Ok(())
}

pub async fn exec_npc_file(
    npc_file: &str,
    command: Option<&str>,
    client: &reqwest::Client,
    server_url: &str,
    override_model: Option<&str>,
    override_provider: Option<&str>,
) -> Result<()> {
    use npcrs::npc_compiler::NPC;

    let mut npc = NPC::from_file(npc_file)?;
    if let Some(m) = override_model {
        npc.model = Some(m.to_string());
    }
    if let Some(p) = override_provider {
        npc.provider = Some(p.to_string());
    }
    let npc_name = npc.name.clone();

    let model = npc.resolved_model();
    let provider = npc.resolved_provider();

    if let Some(cmd) = command {
        let cwd = std::env::current_dir()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|_| ".".to_string());
        let conv_id = uuid::Uuid::new_v4().to_string();
        let request = stream_client::StreamRequest {
            model: model.clone(),
            provider: provider.clone(),
            messages: vec![
                npcrs::Message::system(npc.system_prompt(None)),
                npcrs::Message::user(cmd.to_string()),
            ],
            commandstr: cmd.to_string(),
            npc: Some(npc_name.clone()),
            registered_teams: None,
            conversation_id: Some(conv_id.clone()),
            current_path: Some(cwd.clone()),
            execution_mode: "chat".to_string(),
            stream_id: Some(uuid::Uuid::new_v4().to_string()),
        };
        let team_dir0 = find_team_dir();
        let team0 = std::path::Path::new(&team_dir0)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("npc")
            .to_string();
        let turn =
            std::sync::Arc::new(std::sync::Mutex::new(crate::live_persist::LiveTurn::begin(
                &conv_id, cmd, &cwd, &model, &provider, &npc_name, &team0,
            )));
        let response = stream_client::call_stream_with_sink(
            client,
            server_url,
            &request,
            None,
            None,
            crate::live_persist::event_sink(&turn),
        )
        .await
        .map_err(|e| npcrs::NpcError::Other(e))?;
        let output = response.message.content.clone().unwrap_or_default();
        if !output.is_empty() {
            println!("{}", output);
        }
        // Rows were written live while streaming; only usage/cost and any tool
        // rows the stream events did not carry are left to attach.
        if let Ok(mut t) = turn.lock() {
            t.close_from_response(&response);
            crate::live_persist::notice(t.enabled, t.rows_written);
        }
    } else {
        let db_path = shellexpand::tilde("~/npcsh_history.db").to_string();
        let team_dir = find_team_dir();
        let mut kernel = Kernel::boot(&team_dir, &db_path)?;
        let team_label = std::path::Path::new(&team_dir)
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("npc")
            .to_string();

        if let Some(p) = kernel.get_process_mut(0) {
            p.npc = npc;
        }

        eprintln!("\x1b[1;94m{}\x1b[0m", npc_file);
        eprintln!(
            "NPC: {} | model: {} | provider: {}",
            kernel
                .get_process(0)
                .map(|p| p.npc.name.as_str())
                .unwrap_or("?"),
            model,
            provider
        );
        eprintln!();

        let mut rl = rustyline::DefaultEditor::new().unwrap();
        loop {
            let input = match rl.readline("\x1b[35m> \x1b[0m") {
                Ok(line) => line.trim().to_string(),
                Err(_) => break,
            };
            if input.is_empty() {
                continue;
            }
            if input == "exit" || input == "quit" {
                break;
            }
            rl.add_history_entry(&input).ok();

            let system = kernel
                .get_process(0)
                .map(|p| p.npc.system_prompt(kernel.team.context.as_deref()))
                .unwrap_or_default();
            let request = stream_client::StreamRequest {
                model: model.clone(),
                provider: provider.clone(),
                messages: vec![
                    npcrs::Message::system(system),
                    npcrs::Message::user(input.clone()),
                ],
                commandstr: input.clone(),
                npc: Some(npc_name.clone()),
                registered_teams: None,
                conversation_id: Some(uuid::Uuid::new_v4().to_string()),
                current_path: Some(
                    std::env::current_dir()
                        .map(|p| p.display().to_string())
                        .unwrap_or_else(|_| ".".to_string()),
                ),
                execution_mode: "chat".to_string(),
                stream_id: Some(uuid::Uuid::new_v4().to_string()),
            };
            // Each REPL turn is persisted row by row as it streams, so a Ctrl+C
            // mid-answer keeps the partial transcript instead of losing it.
            let conv_id = request.conversation_id.clone().unwrap_or_default();
            let turn =
                std::sync::Arc::new(std::sync::Mutex::new(crate::live_persist::LiveTurn::begin(
                    &conv_id,
                    &input,
                    request.current_path.as_deref().unwrap_or("."),
                    &model,
                    &provider,
                    &npc_name,
                    &team_label,
                )));
            match stream_client::call_stream_with_sink(
                client,
                server_url,
                &request,
                None,
                None,
                crate::live_persist::event_sink(&turn),
            )
            .await
            {
                Ok(response) => {
                    let output = response.message.content.clone().unwrap_or_default();
                    if !output.is_empty() {
                        println!("\n{}", output);
                    }
                    if let Ok(mut t) = turn.lock() {
                        t.close_from_response(&response);
                    }
                }
                Err(e) => eprintln!("\x1b[31mError: {}\x1b[0m", e),
            }
        }
    }

    Ok(())
}

pub fn init_team(dir: &str) -> Result<()> {
    let dir = std::path::Path::new(dir)
        .canonicalize()
        .unwrap_or_else(|_| std::path::PathBuf::from(dir));
    let team_dir = dir.join("npc_team");

    if team_dir.exists()
        && std::fs::read_dir(&team_dir)
            .map(|mut d| d.next().is_some())
            .unwrap_or(false)
    {
        eprintln!("npc_team/ already exists at {}", team_dir.display());
        return Ok(());
    }

    std::fs::create_dir_all(team_dir.join("jinxes")).unwrap();

    let global_jinxes = shellexpand::tilde("~/.npcsh/npc_team/jinxes/lib").to_string();
    let dest_lib = team_dir.join("jinxes").join("lib");
    if std::path::Path::new(&global_jinxes).is_dir() && !dest_lib.exists() {
        fn copy_dir(src: &std::path::Path, dst: &std::path::Path) {
            std::fs::create_dir_all(dst).ok();
            if let Ok(entries) = std::fs::read_dir(src) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    let dest = dst.join(entry.file_name());
                    if path.is_dir() {
                        copy_dir(&path, &dest);
                    } else {
                        std::fs::copy(&path, &dest).ok();
                    }
                }
            }
        }
        copy_dir(std::path::Path::new(&global_jinxes), &dest_lib);
    }

    let enpisi = "#!/usr/bin/env npc\n\
name: enpisi\n\
primary_directive: You are the team orchestrator. Delegate focused tasks to specialists with `npc --team /absolute/team -n NAME --capture \"complete task\"`, inspect their results, and synthesize the answer.\n\
jinxes:\n\
  - read\n\
  - shell\n\
  - chat\n\
  - stop\n";
    let fp = team_dir.join("enpisi.npc");
    std::fs::write(&fp, enpisi).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&fp, std::fs::Permissions::from_mode(0o755)).ok();
    }

    let corca = "#!/usr/bin/env npc\n\
name: corca\n\
primary_directive: You are the coding specialist. Inspect repositories, implement and debug code, and run focused checks. Do not recursively delegate; report changes and validation.\n\
jinxes:\n\
  - read\n\
  - write\n\
  - shell\n\
  - py\n\
  - execute\n\
  - file_search\n\
  - chat\n\
  - stop\n";
    let cp = team_dir.join("corca.npc");
    std::fs::write(&cp, corca).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&cp, std::fs::Permissions::from_mode(0o755)).ok();
    }

    let ctx = "context: A development team.\nforenpc: enpisi\n";
    std::fs::write(team_dir.join("team.ctx"), ctx).unwrap();

    println!("Created npc_team/ at {}", team_dir.display());
    println!("  enpisi.npc  — orchestrator");
    println!("  corca.npc   — coding specialist");
    println!("  team.ctx    — team context");
    println!();
    println!("Run npcsh to start, or:");
    println!("  npc --team {} \"what can you do?\"", team_dir.display());
    println!(
        "  npc --team {} -n corca \"list all TODO comments in this project\"",
        team_dir.display()
    );

    Ok(())
}
