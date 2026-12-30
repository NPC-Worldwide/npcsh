---
name: shell-guide
description: Reference guide for npcsh and npc CLIs: modes, commands, agents, jinxes, delegation, and team setup.
source_jinx: npcsh/npc_team/jinxes/skills/shell-guide.jinx
engine: skill
---

# shell-guide

Reference guide for npcsh and npc CLIs: modes, commands, agents, jinxes, delegation, and team setup.

## What-Is-Npcsh

`npcsh` is the main NPC OS shell: a Rust REPL built on `npcrs` that connects to an `npcpy.serve` backend.
It loads a team, runs an interactive prompt, dispatches commands, and manages conversation history.


## Modes

- `/agent`: full agent mode — tools, bash, LLM. Plain non-command text goes to the LLM; recognized bash commands run locally.
- `/chat`: LLM-only, no tools.
- `/cmd`: bash first, LLM fallback if the input is not a runnable command.
Switch modes with the slash commands or bare `agent`, `chat`, `cmd` aliases.


## Core-Commands

Core commands always start with `/`:
- Modes: `/agent`, `/chat`, `/cmd`
- Terminal UIs: `/ctx`, `/git`, `/jinxes`, `/kg`, `/loop`, `/loops`, `/memories`, `/model`, `/ps`, `/stats`, `/team`
- System / Config: `/clear`, `/config`, `/flush`, `/history`, `/reattach`
- System Commands: `/init`, `/reload`, `/sync`, `/update`, `/verbose`
- Info: `/exit`, `/help`, `/quit`, `/tutorial`
Run `/help` in the shell to see the live list.


## Jinx-Invocation

Jinxes are invoked by name without a leading slash: `compress`, `file_search pattern=*.py`.
Use `/jinxes` to browse the loaded catalog.
Tab completion works for `@npcs`, `/commands`, jinx names, and file paths.


## Npc-Addressing

`@npc` switches the active process to that NPC across registered teams.
`@npc command` delegates a single command to the NPC without changing the active process.


## Team-Sync

`/sync` downloads the latest release tarball and copies default team files into `~/.npcsh/npc_team`.
It preserves the `usr/` directory and any user-defined keys in `npcsh.ctx`.
On startup a hint is shown if the recorded `team_version` does not match `npcsh`.


## Init-And-Rc

`/init --force` creates `~/.npcsh/`, `~/.npcsh/bin/`, and `~/.npcsh/npc_team/`.
`~/.npcshrc` is sourced on startup; common vars: `NPCSH_CHAT_MODEL`, `NPCSH_CHAT_PROVIDER`, `NPCSH_DEFAULT_MODE`, `NPCSH_MEMORY`.


## Cli-Entry-Points

Use `npcsh` for a persistent interactive shell and `npc` for one-shot agents, workflows,
team initialization, and external agent-coder launches. Both resolve the active team from
an explicit `--team DIR` or team name, project layout/preferences, registered teams, then
the global team. An explicit `--team` takes precedence. `--version` prints the version;
`npcsh --help` prints its options.
`npc` uses `-pr/--provider`; `npcsh` uses `-p/--provider`. Both use `-n/--npc` and
`-m/--model`. These flags override the selected NPC for that invocation.
The tools available to an agent come from that NPC's `jinxes:` catalog, not from every
jinx in the team. Use a tool-capable provider such as an appropriately configured Ollama,
OpenAI, Anthropic, or OpenAI-like model for jinx agent loops. CLI-backed LLM providers
(claude/codex/gemini/opencode) take a separate one-completion path here and do not execute
the NPC's tool catalog through this loop.


## Npcsh-Cli

`npcsh` starts the interactive shell with the team's forenpc.
`npcsh -n NAME` selects a named NPC; `-m MODEL` and `-p PROVIDER` override its backend.
`npcsh -c "task"` / `npcsh --command "task"` runs a tool-enabled one-shot agent loop.
Add `--yolo` to auto-approve permissions for that process. `--refresh` deletes and
re-syncs the global default team; `--skip-migrations` bypasses database migrations.
`npcsh /path/to/script.nsh` executes a non-interactive NPC shell script using the same
team and agent-turn machinery. Use `npcsh --help` for the live option summary.


## Npc-Cli

`npc [--team DIR] "prompt" [-n NAME] [-m MODEL] [-pr PROVIDER] [--capture]` runs a fresh,
multi-turn agent loop. With no `-n`, it selects the team's `forenpc`; with `-n`, it selects
that NPC from the selected or registered teams and errors if the name is unknown. It exits
after a final answer or the `stop` tool, with a bounded number of turns.
One-shot `npc` and `npcsh -c` sessions auto-approve their tool permissions; do not treat
them as sandboxed. Each invocation is a new process, not a continuation of the caller's
conversation. It inherits the caller's working directory and environment. Include the
repository, objective, constraints, and expected deliverable in the task.
`--capture` suppresses incremental terminal rendering and prints the final answer on
stdout for orchestration. Normal rendering is on stderr; stdout is not guaranteed to
contain the response without `--capture`. If a specialist ends with only `stop`, capture
mode requests one final non-tool report turn.
`npc --team DIR /absolute/path/to/file.jinx [name=value|positional args...]` directly
executes that workflow with the team's forenpc and full jinx catalog. It is deterministic
workflow execution, not an agent turn. The file path is required; a bare catalog jinx name
is instead interpreted as an agent prompt. Use `npcsh` interactively for named invocation:
`jinx_name name=value` (no leading slash).
`npc /absolute/path/to/file.npc "prompt"` currently runs standalone NPC chat without the
team tool catalog. With no prompt it starts a standalone NPC chat REPL. Use the named
`npc -n NAME "task"` form for a tool-enabled specialist agent.
`npc init [dir]` creates `npc_team/` with enpisi as forenpc and corca as coding specialist,
copying the available global jinx library into the new team.


## Cli-Delegation

An orchestrator with the shell tool can run:
`npc --team /absolute/path/to/npc_team -n corca --capture "Implement X in /absolute/repository; verify Y."`
The parent shell captures the final answer for review; set its `timeout` input high enough
for the task (for example 600 seconds). Quote the task as one shell argument and run
specialists sequentially by default. Do not recursively invoke the orchestrator. Prefer
named NPCs for agent work and direct `.jinx` paths for deterministic workflows.
The CLI child shares the configured backend and environment but not the parent's messages;
inspect its exit status and returned report. The child's full transcript is persisted in
the history database. Avoid concurrent calls when backend/team state could conflict.


## Mcp-And-Agent-Coders

`npc mcp-server [TEAM_DIR] [--npc NAME]` runs the stdio MCP server exposing the selected
team's jinxes as MCP tools; an optional NPC narrows the exposed catalog and supplies its
persona. This is an MCP integration, not an agent-turn invocation.
`npc claude|codex|gemini|opencode|aider|amp [--npc NAME] [-- TOOL_ARGS]` launches the
external agent coder with team context and jinx access through that MCP server. The same
coder names are intercepted in interactive `npcsh`. The external coder's own tool loop
then performs the work; this differs from `npc -n NAME "task"`.


## History-And-State

Conversation history is stored in `~/npcsh_history.db` (SQLite).
`/history` shows the current conversation; `/flush N` removes the last N messages.
`/reattach [path|all]` lets you resume prior conversations from the database.


## Startup-Flow

1. `npcsh` starts, loads `~/.npcshrc`, ensures the memory pref.
2. Resolves the team directory (`~/.npcsh/npc_team` by default).
3. Ensures the `npcpy.serve` backend is running.
4. Boots the kernel, loads the team, and enters the REPL.
5. Prints a sync hint if the default team files are out of date.


## Customization

Users can add jinxes to `jinxes/usr/` and custom context keys to `npcsh.ctx`.
Both survive `/sync` updates. Framework jinxes live in `jinxes/lib/core/`, `jinxes/lib/search/`, and `jinxes/skills/`.
