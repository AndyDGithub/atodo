import json
import re
import time

from atodo.state import AgentState
from atodo.tools import shell
from atodo.tools.llm import get_llm, invoke_llm

_FIXED_PROBES = [
    "uname -a",
    "cat /etc/os-release 2>/dev/null | head -6",
    "id",
    "which pacman apt dnf brew 2>/dev/null | head -3",
    (
        "for t in python3 pip pip3 node npm cargo git curl wget rsync "
        "jq tar zip unzip make cmake gcc ffmpeg; do "
        "  command -v \"$t\" >/dev/null 2>&1 "
        "    && echo \"$t: ok\" "
        "    || echo \"$t: not found\"; "
        "done"
    ),
    "pwd && ls -la",
]


def audit_system(state: AgentState) -> dict:
    t0 = time.perf_counter()
    print("\n🔍 Auditing system...")
    cwd = state["working_dir"]
    # Les sondes tournent dans le même bac à sable que le script : le modèle voit
    # l'environnement réel où son script s'exécutera. Jamais de réseau pour l'audit.
    sandboxed = state.get("sandbox", True)

    # Step 1: fixed baseline probes
    fixed_parts = []
    for cmd in _FIXED_PROBES:
        stdout, stderr, rc, cwd = shell.run(cmd, cwd, sandboxed=sandboxed)
        output = (stdout or stderr).strip()
        if output:
            fixed_parts.append(f"$ {cmd}\n{output}")

    baseline = "\n\n".join(fixed_parts)
    print(f"  Baseline: {len(baseline)} chars")

    # Step 2: ask the model what else to check for this specific task
    llm = get_llm(state["model"])
    extra_prompt = (
        f"Task: {state['prompt']}\n\n"
        f"System baseline:\n{baseline}\n\n"
        "What additional shell commands (max 5, POSIX only — ls/find/cat/echo/test) "
        "are needed to verify system capabilities specific to this task? "
        "Return ONLY a JSON array of strings. If nothing more is needed, return []."
    )

    extra_commands: list[str] = []
    try:
        raw = invoke_llm(llm, extra_prompt)
        m = re.search(r'\[.*?\]', raw, re.DOTALL)
        if m:
            parsed = json.loads(m.group(0))
            if isinstance(parsed, list):
                extra_commands = [c for c in parsed if isinstance(c, str)][:5]
    except Exception:
        pass

    # Sans bac à sable, ces commandes choisies par le modèle doivent être validées à la main.
    if extra_commands and not sandboxed:
        print("  Extra probes proposed by the model (NO SANDBOX):")
        for cmd in extra_commands:
            print(f"    $ {cmd}")
        if input("  Run them? [y/N]: ").strip().lower() != "y":
            extra_commands = []

    # Step 3: run extra probes
    extra_parts = []
    for cmd in extra_commands:
        stdout, stderr, rc, cwd = shell.run(cmd, cwd, sandboxed=sandboxed)
        output = (stdout or stderr).strip()
        if output:
            extra_parts.append(f"$ {cmd}\n{output}")

    if extra_parts:
        print(f"  {len(extra_parts)} task-specific probe(s) run")

    system_context = baseline
    if extra_parts:
        system_context += "\n\n## Task-specific probes\n" + "\n\n".join(extra_parts)

    elapsed = time.perf_counter() - t0
    existing = state.get("node_timings", {})
    return {
        "system_context": system_context,
        "working_dir": cwd,
        "node_timings": {**existing, "audit_system": elapsed},
    }
