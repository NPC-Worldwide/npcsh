//! npcpy backend lifecycle: spawn, health-poll, restart, and diagnostics.
//!
//! This lives in the library rather than in `main.rs` because both `npcsh` and
//! `npc` need it. They used to carry separate copies, which drifted: `npc` kept
//! the old version that discarded backend stderr and burned the full startup
//! budget on a misconfigured interpreter.

const DIM: &str = "\x1b[90m";
const RESET: &str = "\x1b[0m";

/// PID of the npcpy server this process spawned, if any.
///
/// Used by `restart_server` so it can stop the backend without depending on
/// `lsof`, which is absent on many minimal Linux and Windows images.
static BACKEND_PID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Cheaply check that `npcpy` is importable from the selected interpreter.
///
/// This uses `find_spec` rather than `import npcpy`, because a real import
/// pulls in torch and litellm and costs ~10s — which would double every cold
/// start. `find_spec` is a few hundredths of a second, and catches the two
/// common misconfigurations: no such interpreter, and `npcpy` not installed in
/// it. Anything subtler is diagnosed from the backend log on failure.
fn verify_npcpy_locatable(python: &str) -> std::result::Result<(), String> {
    const PROBE: &str = "import importlib.util, sys\n\
                         sys.exit(0 if importlib.util.find_spec('npcpy') else 1)";

    let out = std::process::Command::new(python)
        .arg("-c")
        .arg(PROBE)
        .stdin(std::process::Stdio::null())
        .output();

    match out {
        Ok(o) if o.status.success() => Ok(()),
        Ok(o) => {
            let stderr = String::from_utf8_lossy(&o.stderr);
            let last = stderr
                .lines()
                .rev()
                .find(|l| !l.trim().is_empty())
                .map(|l| format!("\n  {l}"))
                .unwrap_or_default();
            Err(format!(
                "the backend interpreter `{python}` cannot find the npcpy package.{last}\n  \
                 Install the backend with: {python} -m pip install npcpy\n  \
                 or point npcsh at an interpreter that has it: export NPCSH_BACKEND_PYTHON=/path/to/python"
            ))
        }
        Err(e) => Err(format!(
            "could not execute the backend interpreter `{python}`: {e}\n  \
             Set NPCSH_BACKEND_PYTHON to a Python 3.10+ interpreter with npcpy installed."
        )),
    }
}

/// Run a real `import npcpy` and return the last error line.
///
/// Only used to explain a failure that already happened, so the ~10s cost is
/// paid once, on the error path, instead of on every start.
fn npcpy_import_error(python: &str) -> Option<String> {
    let out = std::process::Command::new(python)
        .arg("-c")
        .arg("import npcpy")
        .stdin(std::process::Stdio::null())
        .output()
        .ok()?;
    if out.status.success() {
        return None;
    }
    let stderr = String::from_utf8_lossy(&out.stderr);
    stderr
        .lines()
        .rev()
        .find(|l| !l.trim().is_empty())
        .map(|l| l.to_string())
}

/// Return the last `n` lines of a log file, or an empty string.
fn tail_log(path: &std::path::Path, n: usize) -> String {
    let Ok(text) = std::fs::read_to_string(path) else {
        return String::new();
    };
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(n);
    lines[start..].join("\n")
}

pub async fn ensure_server_running(
    client: &reqwest::Client,
    server_url: &str,
) -> std::result::Result<(), String> {
    if client
        .get(server_url)
        .timeout(std::time::Duration::from_secs(2))
        .send()
        .await
        .is_ok()
    {
        return Ok(());
    }

    let python = std::env::var("NPCSH_BACKEND_PYTHON").unwrap_or_else(|_| "python3".to_string());

    // Fail fast and legibly when the interpreter is wrong, instead of spending
    // a full startup budget waiting on a process that is guaranteed to die.
    verify_npcpy_locatable(&python)?;

    let teams_yaml = std::env::var("NPCSH_TEAM_YAML")
        .unwrap_or_else(|_| shellexpand::tilde("~/.npcsh/teams.yaml").to_string());
    let user_team_dir = shellexpand::tilde("~/.npcsh/npc_team").to_string();

    let host = crate::server_host();
    let port = crate::server_port();

    // Keep the backend's stderr. It used to go to /dev/null, which left startup
    // failures with nothing to diagnose.
    let log_dir = shellexpand::tilde("~/.npcsh/logs").to_string();
    let _ = std::fs::create_dir_all(&log_dir);
    let log_path = std::path::Path::new(&log_dir).join("npcpy-server.log");

    let mut cmd = tokio::process::Command::new(&python);
    cmd.arg("-u")
        .arg("-m")
        .arg("npcpy.serve")
        .arg("--host")
        .arg(&host)
        .arg("--port")
        .arg(&port)
        .arg("--dir")
        .arg(&user_team_dir)
        .arg("--teams-yaml")
        .arg(&teams_yaml)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .kill_on_drop(false);

    // The log is shared by every backend this user starts, so mark where this
    // attempt begins; otherwise a tail can show an earlier session's output.
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
    {
        use std::io::Write;
        let _ = writeln!(
            f,
            "\n===== npcsh backend spawn {} pid={} {}:{} =====",
            chrono::Local::now().format("%Y-%m-%d %H:%M:%S"),
            std::process::id(),
            host,
            port
        );
        let _ = f.flush();
        match f.try_clone() {
            Ok(f2) => {
                cmd.stderr(std::process::Stdio::from(f2));
            }
            Err(_) => {
                cmd.stderr(std::process::Stdio::null());
            }
        }
    } else {
        cmd.stderr(std::process::Stdio::null());
    }

    eprintln!(
        "{DIM}  starting backend ({python} -m npcpy.serve) on {host}:{port} (first run can take ~15s){RESET}"
    );

    let child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn npcpy.serve: {e}"))?;

    if let Some(pid) = child.id() {
        BACKEND_PID.store(pid, std::sync::atomic::Ordering::SeqCst);
    }

    // A cold `npcpy.serve` import pulls in litellm/torch and takes ~10-15s
    // before Flask can bind its port. Poll the cheap /api/health route, and
    // poll quickly at first so a warm start (or an already-warm Python) is
    // picked up immediately instead of after a fixed delay.
    let budget_secs = std::env::var("NPCSH_SERVER_STARTUP_ATTEMPTS")
        .ok()
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(120)
        / 2;
    let budget = std::time::Duration::from_secs(u64::from(budget_secs.max(5)));
    let health_url = format!("{}/api/health", server_url.trim_end_matches('/'));
    let started = std::time::Instant::now();

    while started.elapsed() < budget {
        // 100ms for the first 3s, then back off to 400ms.
        let interval = if started.elapsed() < std::time::Duration::from_secs(3) {
            std::time::Duration::from_millis(100)
        } else {
            std::time::Duration::from_millis(400)
        };
        tokio::time::sleep(interval).await;

        if client
            .get(&health_url)
            .timeout(std::time::Duration::from_secs(2))
            .send()
            .await
            .map(|r| r.status().is_success())
            .unwrap_or(false)
        {
            return Ok(());
        }
    }

    // The process died or never bound. Ask the interpreter why, once.
    let import_err = npcpy_import_error(&python)
        .map(|e| format!("\n  `import npcpy` failed: {e}"))
        .unwrap_or_default();

    let tail = tail_log(&log_path, 25);
    let detail = if tail.trim().is_empty() {
        String::new()
    } else {
        format!("\n--- {} (last 25 lines) ---\n{tail}", log_path.display())
    };

    Err(format!(
        "npcpy server did not become reachable after spawn (waited {}s).{import_err}\n  \
         Check {} for the backend log.{}",
        budget.as_secs(),
        log_path.display(),
        detail
    ))
}

pub async fn restart_server(
    client: &reqwest::Client,
    server_url: &str,
) -> std::result::Result<(), String> {
    let port = crate::server_port();

    // Kill the backend we spawned, if we still know its pid. This works even
    // when `lsof` is unavailable.
    let tracked = BACKEND_PID.swap(0, std::sync::atomic::Ordering::SeqCst);
    if tracked > 0 {
        let _ = tokio::process::Command::new("kill")
            .args(["-9", &tracked.to_string()])
            .output()
            .await;
    }

    // Fall back to whoever is holding the port, for backends we did not spawn
    // in this process (an earlier session, or a manual `npcpy.serve`).
    match tokio::process::Command::new("lsof")
        .args(["-ti", &format!("tcp:{}", port)])
        .output()
        .await
    {
        Ok(output) if !output.stdout.is_empty() => {
            let pids: Vec<u32> = String::from_utf8_lossy(&output.stdout)
                .split_whitespace()
                .filter_map(|s| s.parse().ok())
                .collect();
            for pid in pids {
                let _ = tokio::process::Command::new("kill")
                    .args(["-9", &pid.to_string()])
                    .output()
                    .await;
            }
        }
        _ => {}
    }

    // Wait for the port to be free.
    for _ in 0..20 {
        if client
            .get(server_url)
            .timeout(std::time::Duration::from_millis(200))
            .send()
            .await
            .is_err()
        {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }

    ensure_server_running(client, server_url).await
}
