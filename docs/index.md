# npcsh Documentation

`npcsh` is a shell for portable, composable multi-agent teams. Team context, agents, and tools are defined as plain files; the shell compiles them into a live multi-agent system you can chat with, schedule, or extend with custom tools.

## Quick Links

- [Installation Guide](installation.md)
- [Skills](skills.md) — knowledge-content jinxes with progressive section disclosure

## The Team

The bundled team is led by `enpisi`, the default orchestrator. Enpisi understands requests,
delegates focused tasks to specialists, reviews their output, and synthesizes the final response.
`corca` is the coding/shell specialist; `alicanto` handles research, `kadiefa` exploration,
`frederic` math and explanations, and `plonk` browser/desktop automation. Switch to an agent
inside the shell with `/<agent>` or ask a one-off with `@<agent>`:

```bash
npcsh> @corca refactor the auth module and add tests
npcsh> @alicanto summarize the last three papers on transformers
```

## Commands

`npcsh` separates **slash commands** from **team jinxes**:

- **Slash commands** are built into the shell itself (mode switches like `/agent`, TUIs like `/git`, housekeeping like `/clear`, `/help`, `/exit`, ...). They exist regardless of which — or any — team is loaded.
- **Jinxes** are reusable tools your *team* defines (`.jinx` files under `npc_team/jinxes/`). You run them by name, they appear or disappear as you switch teams, and `/jinxes` lists whatever this session's team provides.

See [Commands](commands.md) for the full built-in slash-command table.

The CLI also exposes agents via `npc`:

```bash
# Run a tool-enabled specialist agent turn in the current directory.
npc --team /absolute/path/to/npc_team -n corca --capture "refactor the auth module and verify it"
npc -n alicanto "summarize the last three papers on transformers"
# Omit -n to use the team's forenpc (enpisi in the bundled team).
npc "help me plan and implement this change"
# Execute a specific workflow file with named or positional inputs.
npc /absolute/path/to/file.jinx name=value
```

The `npc -n NAME "task"` form runs a multi-turn agent loop, not a single chat response. It starts
fresh and does not inherit the caller's conversation, so delegated tasks must include their context.
An explicit `--team` overrides the saved team preference. `--capture` suppresses incremental
rendering and emits the final answer on stdout, making it suitable for CLI delegation. One-shot
sessions auto-approve their tool permissions. By contrast, `npc file.npc "prompt"` is
standalone NPC chat and `npc file.jinx ...` is direct workflow execution, not an agent turn.

## Agent Coders

Run external AI coding agents as a team NPC, directly from the shell. Type `claude`, `codex`, `gemini`, `opencode`, ... inside npcsh, or via `npc <coder>`:

- npcsh shows an agent picker (or honors `--npc <name>`),
- registers the NPC MCP server with the coder, and
- injects the persona through the coder's own CLI args — no files written to your project.

See [Agent Coders](agent-coders.md) for the full flow.

## Ctrl+R History Search

At the npcsh prompt, `Ctrl+R` opens a reverse-i-search over `~/.npcsh_history` (deduped, most-recent-first). Type to narrow, `Ctrl+R`/Down cycles, Enter accepts into the input buffer, Esc or Ctrl+G aborts.

## Line Editing

The prompt follows standard readline bindings:

| Key | Action |
|-----|--------|
| `Ctrl+A` / `Home` | Move to the start of the line |
| `Ctrl+E` / `End` | Move to the end of the line |
| `Ctrl+R` | Reverse history search |
| `Ctrl+T` | Show the last thinking block from the previous turn |
| `Ctrl+O` | Show the last tool calls from the previous turn |
| `Esc`, `Ctrl+C` | Cancel / interrupt |
| `Ctrl+D` | EOF on an empty line |

## The CAT Data Layer

Everything customizable in `npcsh` lives as simple files across three layers:

| Layer | Files | Purpose |
|-------|-------|---------|
| **Context** | `.ctx` / `team.ctx` / `npc_team/*.ctx` | Shared team context: default model/provider, env vars, MCP servers |
| **Agents** | `.npc`, `agents.md`, `agents/` | Agent definitions: name, persona, directive, model/provider, and jinxes |
| **Tools** | `.jinx`, `skills/` | Reusable tools and workflows that agents invoke by name |

Files can live inside `npc_team/` or at the project root. The agent layer can use `.npc` files, a single `agents.md`, or an `agents/` directory — these are alternatives, not a required combination.

Because these are ordinary files, you can version them in git, share them across projects, and drop in agent definitions from other ecosystems.

## Contributing

Contributions are welcome! Submit issues and pull requests on the [GitHub repository](https://github.com/npc-worldwide/npcsh).

## License

This project is licensed under the MIT License.
