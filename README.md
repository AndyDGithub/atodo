# atodo — Agentic TODO

Execute long, multi-step tasks autonomously using a local LLM (Ollama + LangGraph).

## Install

```bash
# 1. Install Ollama
yay -S ollama
sudo systemctl enable --now ollama

# 2. Pull a model (good default for coding tasks)
ollama pull qwen2.5-coder:7b

# 3. Install atodo
cd ~/atodo
pip install -e . --break-system-packages
```

## Usage

```bash
# Basic usage (will ask before each command)
atodo --prompt "Set up this project following the README and run the tests"

# Admin mode — no confirmation required (inside the sandbox)
atodo --prompt "Compute the monthly payment of a 200k loan at 4% over 20 years" --admin

# Network inside the sandbox (curl, pip download…)
atodo --prompt "Download the dataset listed in data/README and check its hash" --network --admin

# Docker / sudo / pacman need the real system: no sandbox, always asks before running
atodo --prompt "Start docker compose, test all endpoints with curl, write a report, then stop" --no-sandbox

# Use a more powerful model
atodo --prompt "Refactor auth to use JWT" --model qwen2.5-coder:14b --admin

# Run in a specific directory (the only writable place in the sandbox)
atodo --prompt "Summarize the errors in the logs" --dir ~/projects/myapp --admin
```

## Security: sandbox (bubblewrap)

Generated scripts and the system probes run in a [bubblewrap](https://github.com/containers/bubblewrap) sandbox
(`atodo/tools/sandbox.py`), because a script written by a model can be steered by prompt injection
(a hub note, a README, a web page).

| Inside the sandbox | |
|---|---|
| `--dir` | read/write, same path as outside |
| `/usr`, `/etc`, `/opt` | read-only |
| `/home`, `/run`, `/tmp` | empty, discarded at the end: no `~/.ssh`, no hub token, no docker socket |
| network | off, `--network` to enable |
| environment | cleared (no tokens, no `SSH_AUTH_SOCK`) |
| sudo | impossible (`no_new_privs`) |
| limits | timeout; memory 4G and 512 processes when a systemd user session exists |

- No bwrap, or `--dir` is your home (or a parent, or `~/.ssh`, `~/.config`…): atodo stops before running anything.
- Why not Docker: the docker daemon runs as root and the `docker` group is root-equivalent; bwrap needs neither.
- `--no-sandbox` restores full access for docker/sudo/pacman tasks; every script and model-chosen probe then asks for confirmation, even with `--admin`.

## Exact math: `maxima-calc` and `sage-calc`

`~/.local/bin/cas-calc` (with links `maxima-calc`, `sage-calc`) runs Maxima or Sage in their own sandbox
(no network, no files, `CAS_TIMEOUT`=60 s, `CAS_MEM`=2G). They are mounted inside the atodo sandbox and the
model is told to cross-check numeric results with both.

```bash
maxima-calc 'load(finance)$ annuity_pv(0.04/12, 200000, 240);'   # 1211.96 (Excel PMT, argument order differs)
maxima-calc -q 'load(finance)$ print(annuity_pv(0.04/12, 200000, 240))$'  # -q: only print() output, for scripts
sage-calc 'var("x"); print(integrate(x*exp(-x), x, 0, oo))'       # 1
```

## Workflow (LangGraph)

```
gather_context → understand_request → build_plan → [loop]:
    find_best_solution (proposes 2-3 approaches, picks best)
    → execute_step (runs shell commands, respects --admin)
    → verify_step (checks if goal achieved, retries up to 3x)
→ finalize (writes report)
```

## Knowledge hub (optional)

Before each script, atodo searches the hub (MCP server) and adds the best notes to the prompt.
Models that support tools (gpt-oss, qwen3) can also search by themselves, read-only.
When an error is fixed (exit code 0 and verified), it is recorded in the hub, tagged `a-relire`.
Secrets, e-mails and the home path are masked before anything is sent.

```bash
mkdir -p ~/.config/atodo && chmod 700 ~/.config/atodo
(umask 077; read -rsp 'Token: ' T && printf %s "$T" > ~/.config/atodo/hub_token)
```

`--no-hub` disables it. `ATODO_HUB_URL` changes the address. Without a token or network, atodo runs as before.

## Environment variable

```bash
export ATODO_MODEL=qwen2.5-coder:14b  # override default model
```

## Description
Not provided.

## Prerequisites
Not provided.

## Build
Not provided.

## Run
Not provided.

## Tests
```bash
.venv/bin/python -m pytest -q   # tests/test_sandbox.py checks the isolation for real (skipped without bwrap)
```
