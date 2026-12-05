<p align="center">
  <a href="https://github.com/npc-worldwide/npcsh/blob/main/docs/index.md">
  <img src="https://raw.githubusercontent.com/NPC-Worldwide/npcsh/main/npcsh/npcsh.png" alt="npcsh logo" width=600></a>
</p>

<h1 align="center">npcsh</h1>

<p align="center">
  <strong>The composable multi-agent shell for seamless command-line experiences.</strong>
</p>

<p align="center">
  <a href="https://github.com/npc-worldwide/npcsh/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="License"></a>
  <a href="https://crates.io/crates/npcsh"><img src="https://img.shields.io/crates/v/npcsh.svg" alt="Crates.io"></a>
  <a href="https://npc-shell.readthedocs.io/"><img src="https://img.shields.io/badge/docs-readthedocs-brightgreen.svg" alt="Docs"></a>
</p>

---

`npcsh` interprets bash and natural language seamlessly within a single interface, making the most of LLMs and agents through an interactive shell. Engineer context and design custom Jinja Execution templates (Jinxes) for your agents to invoke for tool-use, prompts, and skills.

Install `npcsh`:

```bash
curl -fsSL https://enpisi.com/install-npcsh.sh | sh
npcsh
```

Ask a question:
```bash
npcsh> what process is listening on port 5337?
```

Delegate to a coding agent:
```bash
npcsh> @corca refactor the auth module and add tests
```

Open the Git TUI after changes:
```bash
npcsh> /git
```

---

## Benchmark Results

The benchmark suite measures how well a model can drive `npcsh` as an agentic shell. It covers 100 tasks across 10 categories, from basic shell commands and file operations to multi-step workflows, debugging, git, and scripting. Each task is scored pass/fail by an automated verifier.

<details>
<summary><b>Scores (100 tasks)</b></summary>

<table>
<tr><th>Maker</th><th>Family</th><th>Model</th><th>Params</th><th>Version</th><th>Score</th></tr>
<tr><td rowspan="10"><b>Alibaba</b></td><td rowspan="10">Qwen</td><td rowspan="6">3.5</td><td>0.8b</td><td>v2.1.25</td><td>59/100 (59%)</td></tr>
<tr><td>2b</td><td>v2.1.25</td><td>86/100 (86%)</td></tr>
<tr><td>4b</td><td>v2.1.25</td><td>96/100 (96%)</td></tr>
<tr><td>9b</td><td>v2.1.25</td><td>91/100 (91%)</td></tr>
<tr><td>35b</td><td>v2.1.5</td><td>97/100 (97%)</td></tr>
<tr><td>397b</td><td>v2.1.7</td><td>96/100 (96%)</td></tr>
<tr><td>3.6</td><td>35b</td><td>v2.1.5</td><td>91/100 (91%)</td></tr>
<tr><td>3.8</td><td>27b</td><td>v2.1.25</td><td>97/100 (97%)</td></tr>
<tr><td rowspan="2">3</td><td>0.6b</td><td>v2.1.25</td><td>15/100 (15%)</td></tr>
<tr><td>1.7b</td><td>v2.1.25</td><td>43/100 (43%)</td></tr>
<tr><td rowspan="2"><b>Ornith</b></td><td rowspan="2">-</td><td rowspan="2">-</td><td>9b</td><td>v2.1.5</td><td>57/100 (57%)</td></tr>
<tr><td>35b</td><td>v2.1.7</td><td>97/100 (97%)</td></tr>
<tr><td><b>Moonshot AI</b></td><td>Kimi</td><td>K2.7-Code</td><td>1t (32b active)</td><td>v2.1.7</td><td>97/100 (97%)</td></tr>
<tr><td><b>Minimax</b></td><td>-</td><td>M3</td><td>428b (23b active)</td><td>v2.1.7</td><td>96/100 (96%)</td></tr>
<tr><td><b>DeepSeek</b></td><td>-</td><td>V4 Flash</td><td>284b (13b active)</td><td>v2.1.7</td><td>95/100 (95%)</td></tr>
<tr><td rowspan="3"><b>Mistral AI</b></td><td rowspan="3">-</td><td>Devstral Small 2</td><td>24b</td><td>v2.1.7</td><td>94/100 (94%)</td></tr>
<tr><td>Devstral 2</td><td>123b</td><td>v2.1.7</td><td>94/100 (94%)</td></tr>
<tr><td>Large 3</td><td>675b</td><td>v2.1.7</td><td>89/100 (89%)</td></tr>
<tr><td><b>North AI Labs</b></td><td>-</td><td>Mini Code 1.0</td><td>30b (3b active)</td><td>v2.1.5</td><td>93/100 (93%)</td></tr>
<tr><td rowspan="5"><b>Google</b></td><td rowspan="5">Gemma</td><td rowspan="5">4</td><td>2b (e2b)</td><td>v2.1.25</td><td>90/100 (90%)</td></tr>
<tr><td>4b (e4b)</td><td>v2.1.25</td><td>88/100 (88%)</td></tr>
<tr><td>4b (e4b)</td><td>v2.1.7</td><td>96/100 (96%)</td></tr>
<tr><td>26b</td><td>v2.1.7</td><td>96/100 (96%)</td></tr>
<tr><td>31b</td><td>v2.1.7</td><td>92/100 (92%)</td></tr>
<tr><td rowspan="3"><b>IBM</b></td><td rowspan="3">Granite</td><td rowspan="3">4.1</td><td>3b</td><td>v2.1.25</td><td>81/100 (81%)</td></tr>
<tr><td>8b</td><td>v2.1.7</td><td>81/100 (81%)</td></tr>
<tr><td>30b</td><td>v2.1.7</td><td>94/100 (94%)</td></tr>
<tr><td rowspan="2"><b>Meta</b></td><td rowspan="2">Llama</td><td rowspan="2">3.2</td><td>3b</td><td>v2.1.25</td><td>16/100 (16%)</td></tr>
<tr><td>8b</td><td>v2.1.25</td><td>23/100 (23%)</td></tr>
<tr><td><b>Prism ML</b></td><td>Bonsai</td><td>2</td><td>9b</td><td>v2.1.25</td><td>96/100 (96%)</td></tr>
<tr><td><b>Xiaomi</b></td><td>MiMo</td><td>2.6</td><td>9.4b</td><td>v2.1.25</td><td>95/100 (95%)</td></tr>
<tr><td><b>Liquid AI</b></td><td>LFM</td><td>3</td><td>1.7b</td><td>v2.1.25</td><td>87/100 (87%)</td></tr>
<tr><td rowspan="2"><b>Thinking Machines Lab</b></td><td rowspan="2">Inkling</td><td>2 Small</td><td>594b total / 17b active</td><td>v2.1.25</td><td>97/100 (97%)</td></tr>
<tr><td>2 Mini</td><td>26.4b</td><td>v2.1.27</td><td>95/100 (95%)</td></tr>
<tr><td><b>Reflection AI</b></td><td>Beam</td><td>-</td><td>501b total / 23b active</td><td>v2.1.25</td><td>94/100 (94%)</td></tr>
<tr><td><b>Muse</b></td><td>Spark</td><td>Open</td><td>816b total / 42b active</td><td>v2.1.25</td><td>98/100 (98%)</td></tr>
<tr><td><b>Zhipu AI</b></td><td>GLM</td><td>4.7 Flash</td><td>32b</td><td>v2.1.25</td><td>91/100 (91%)</td></tr>
</table>

</details>

For a more comprehensive view of npcsh's capabilities and the NPC Context-Agent-Tool data layer, see [ALARA for Agents: Least-Privilege Context Engineering Through Portable Composable Multi-Agent Teams](https://arxiv.org/abs/2603.20380).  

To view traces from benchmark runs for the above models, check out [npcsh-traces](https://hf.co/npc-worldwide).

---

## Installation

### Install script (recommended)

```bash
curl -fsSL https://enpisi.com/install-npcsh.sh | sh
```

This downloads the latest `npcsh` and `npc` Rust binaries — plus `npcshd` when the release publishes it — into `~/.npcsh/bin`, adds that directory to your PATH in your shell rc file, and walks you through installing the `npcpy` Python backend: offering any existing virtualenvs it finds, or a fresh one via `uv`, `pyenv`, or `python3 -m venv`. Then run `npcsh`.

See [Python backend (npcpy)](#python-backend-npcpy) below for details on that requirement.

### Cargo

```bash
cargo install npcsh
```

### Python backend (npcpy)

> **Note:** this is a temporary requirement. The `npcpy` server will be replaced by a Rust-native runner for the AI parsing once [npcrs](https://github.com/npc-worldwide/npcrs) reaches greater stability.

`npcsh` drives the inference loop through a local `npcpy` server, which it spawns automatically on startup — there is nothing to run manually, but the Python interpreter `npcsh` uses must have `npcpy` importable:

```bash
pip install npcpy
```

Requires Python 3.10 or newer.

By default `npcsh` runs `python3 -m npcpy.serve` on `127.0.0.1:5237`. If `npcpy` lives in a non-default Python (a venv, conda env, or pyenv version), point `npcsh` at that interpreter:

```bash
export NPCSH_BACKEND_PYTHON=/path/to/python
```

The server bind address can be changed with `NPCSH_SERVER_HOST` and `NPCSH_SERVER_PORT`. Changing
the port moves both the backend and the client; set `NPCSH_SERVER_URL` only to point at a backend
running elsewhere.

Startup fails immediately, naming the interpreter, when `NPCSH_BACKEND_PYTHON` is not a runnable
Python or does not have `npcpy` installed. If the backend starts but never becomes reachable, the
error includes the tail of `~/.npcsh/logs/npcpy-server.log` — usually a slow first import or a
port already held by a stale process.

A cold start imports `litellm` and `torch` and takes 10–15 s; later starts are near-instant.

Pending schema migrations prompt for confirmation before they run. In a non-interactive context
(CI, piped stdin) the prompt cannot be answered, so startup stops and says so; set
`NPCSH_MIGRATIONS_AUTO_CONFIRM=1` to approve them unattended.

### Keeping up to date

Run `/update` inside `npcsh` to update the Rust binaries and Python backend, or `/sync` to refresh the built-in team files (`npc_team/*`) while preserving any user-defined keys in `npcsh.ctx`.

### Built-in skills

`npcsh` ships with skill jinxes that `@corca` and other agents can invoke as tools:

- `jinxes-guide` — how jinxes, engines, and rendering work
- `npcs-guide` — NPC file format, primary directives, and tool resolution
- `ctx-guide` — team context files and user-defined keys
- `npc-compiler-guide` — how the `npcpy` compiler loads and executes jinxes
- `shell-guide` — shell commands, `/sync`, and PATH/binary behavior
- `git-workflow` — branching, commits, and merge strategy

Skills live under `npc_team/jinxes/skills/` and are compiled through the `skill` macro jinx.

### User-defined context keys

Any key you add to `~/.npcsh/npc_team/npcsh.ctx` that is not in the reserved framework set is preserved across `/sync`. Use this for custom instruction hooks such as `COMPRESSION_INSTRUCTIONS` without editing framework jinxes.

### System dependencies

`npcsh` works with any model provider that LiteLLM supports (Ollama, LM Studio, OpenAI, Anthropic, Gemini, DeepSeek, Minimax, etc.). No single provider is required.

For local models, install one of:

- [Ollama](https://ollama.com) — provider `ollama`
- [LM Studio](https://lmstudio.ai) — provider `lmstudio`
- MLX (Apple Silicon) — provider `mlx`

See [docs/installation.md](docs/installation.md) for provider setup, API keys, and VRAM recommendations.

### Rust build (development)

```bash
cd rust
cargo build --release
cp target/release/npcsh ~/.npcsh/bin/npcsh
cp target/release/npc ~/.npcsh/bin/npc
```

For normal use, install the pre-built release via the install script or cargo. The source build is for development only.

### Configuration

On first run, `npcsh` creates `~/.npcshrc`:

```bash
export NPCSH_CHAT_MODEL=qwen3.5:2b
export NPCSH_CHAT_PROVIDER=ollama
export NPCSH_DEFAULT_MODE=agent
export NPCSH_EMBEDDING_MODEL=nomic-embed-text
export NPCSH_EMBEDDING_PROVIDER=ollama
```

API keys can go in `~/.npcshrc`, `~/.bashrc`, or a project `.env`:

```bash
export OPENAI_API_KEY="your_key"
export ANTHROPIC_API_KEY="your_key"
export GEMINI_API_KEY="your_key"
export DEEPSEEK_API_KEY="your_key"
```

---

## Agent Formats

The agent layer can be written in three formats. They can be mixed; `.npc` files take precedence if names collide.

**`.npc` files** — full-featured YAML agent definitions:

```yaml
#!/usr/bin/env npc
name: analyst
primary_directive: You analyze data and provide insights.
model: qwen3:8b
provider: ollama
jinxes:
  - skills/data-analysis
```

**`agents.md`** — multiple agents in one markdown file:

```markdown
## summarizer
You summarize long documents into concise bullet points.

## fact_checker
You verify claims against reliable sources and flag inaccuracies.
```

**`agents/` directory** — one `.md` file per agent:

```markdown
---
model: gemini-2.5-flash
provider: gemini
---
You translate content between languages while preserving tone and idiom.
```

All formats inherit the team's default model/provider from `team.ctx` when not specified.

---

## Read the Docs

Full guides and API reference at [npcsh.readthedocs.io](https://npc-shell.readthedocs.io/en/latest/).

## Community & Support

[Discord](https://discord.gg/XrjTFmDAna) | [Monthly donation](https://buymeacoffee.com/npcworldwide) | [Merch](https://enpisi.com/shop) | Consulting: info@npcworldwi.de

## Contributing

Contributions welcome! Submit issues and pull requests on the [GitHub repository](https://github.com/npc-worldwide/npcsh).

## License

MIT License.

