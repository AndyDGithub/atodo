#!/usr/bin/env python3
"""atodo — Agentic task executor powered by LangGraph + Ollama."""

import argparse
import os
import subprocess
import sys


def _check_ollama():
    result = subprocess.run(["ollama", "list"], capture_output=True, text=True)
    if result.returncode != 0:
        print("❌ Ollama is not running. Start it with: ollama serve")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="atodo — execute tasks autonomously using a local LLM",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  atodo --prompt "Set up this project following the README and run the tests"
  atodo --prompt "Compute the monthly payment of a 200k loan at 4% over 20 years" --admin
  atodo --prompt "Download the dataset listed in data/README and check its hash" --network
  atodo --prompt "Start docker compose, test all endpoints, write a report, stop" --no-sandbox

Security: scripts run in a bubblewrap sandbox by default (no network, home hidden,
only --dir writable). --no-sandbox always asks for confirmation, even with --admin.
  atodo --prompt "Refactor the auth module to use JWT" --model phi4:14b
  atodo --prompt "Install and configure nginx" --admin --iterations 5
        """,
    )
    parser.add_argument("--prompt", "-p", required=True, help="The task to accomplish")
    parser.add_argument(
        "--admin",
        action="store_true",
        default=False,
        help="Execute the script without asking for confirmation",
    )
    parser.add_argument(
        "--model", "-m",
        default=os.environ.get("ATODO_MODEL", "gpt-oss:20b"),
        help="Ollama model to use (default: gpt-oss:20b, or $ATODO_MODEL)",
    )
    parser.add_argument(
        "--dir", "-d",
        default=os.getcwd(),
        help="Working directory (default: current directory)",
    )
    parser.add_argument(
        "--iterations", "-i",
        type=int,
        default=int(os.environ.get("ATODO_ITERATIONS", "3")),
        metavar="N",
        help="Max script regeneration attempts if the task fails (default: 3)",
    )

    parser.add_argument(
        "--network",
        action="store_true",
        help="Allow network access inside the sandbox (default: no network)",
    )
    parser.add_argument(
        "--no-sandbox",
        action="store_true",
        help="DANGEROUS: run scripts with your full user rights (needed for docker, sudo, pacman). "
             "Always asks for confirmation.",
    )

    parser.add_argument(
        "--no-hub",
        action="store_true",
        help="Do not read from or write to the knowledge hub",
    )

    args = parser.parse_args()

    # First: this also removes the token from the environment inherited by subprocesses.
    from atodo.tools import hub
    hub.connect(enabled=not args.no_hub)

    _check_ollama()

    from atodo.graph import build_graph

    working_dir = os.path.abspath(args.dir)
    if not os.path.isdir(working_dir):
        print(f"❌ Directory not found: {working_dir}")
        sys.exit(1)

    # Vérification avant toute exécution : si l'isolation est impossible, on s'arrête ici.
    from atodo.tools import sandbox
    if not args.no_sandbox:
        try:
            sandbox.check_available()
            working_dir = sandbox.check_working_dir(working_dir)
        except (sandbox.SandboxError, OSError, subprocess.TimeoutExpired) as e:
            print(f"❌ Sandbox unavailable, nothing was executed.\n   {e}")
            print("   (Use --no-sandbox only if you trust the task: it runs with your full rights.)")
            sys.exit(1)
        if not sandbox.resource_limits_active():
            print("⚠️  systemd user session not found: memory/process limits are OFF (timeouts still apply).")
    else:
        print("⚠️  --no-sandbox: generated scripts get FULL access to your files, network and docker.")
        print("   Every script and every model-chosen probe will ask for confirmation.\n")

    initial_state = {
        "prompt": args.prompt,
        "admin": args.admin,
        "model": args.model,
        "working_dir": working_dir,
        "sandbox": not args.no_sandbox,
        "network": args.network,
        "system_context": "",
        "knowledge": "",
        "pending_error": {},
        "confidence": "",
        "script": "",
        "script_output": "",
        "script_rc": -1,
        "status": "running",
        "failure_reason": "",
        "final_report": "",
        "global_iteration": 0,
        "global_max_iterations": args.iterations,
        "iteration_history": [],
        "node_timings": {},
    }

    mode = "OFF ⚠️" if args.no_sandbox else f"on (network {'on' if args.network else 'off'})"
    print(f"🤖 atodo — model: {args.model} | admin: {args.admin} | sandbox: {mode} | max attempts: {args.iterations}")
    print(f"📁 Working directory: {working_dir}")
    print(f"📌 Task: {args.prompt}\n")

    graph = build_graph()
    try:
        graph.invoke(initial_state)
    except KeyboardInterrupt:
        print("\n\n⚠️  Interrupted by user.")
        sys.exit(130)


if __name__ == "__main__":
    main()
