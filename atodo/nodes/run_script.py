import os
import subprocess
import tempfile
import time

from atodo.state import AgentState
from atodo.tools import sandbox


def run_script(state: AgentState) -> dict:
    t0 = time.perf_counter()
    script = state["script"]
    admin = state["admin"]
    cwd = state["working_dir"]

    print("\n📜 Script:")
    print("-" * 50)
    lines = script.splitlines()
    for line in lines[:40]:
        print(f"  {line}")
    if len(lines) > 40:
        print(f"  ... ({len(lines) - 40} more lines)")
    print("-" * 50)

    sandboxed = state.get("sandbox", True)
    network = state.get("network", False)
    if sandboxed:
        mode = "🔒 sandbox, network " + ("ON" if network else "OFF")
    else:
        mode = "⚠️  NO SANDBOX — full access to your account (files, network, docker)"
    print(f"  Mode: {mode}")

    # Sans bac à sable, on demande toujours confirmation, même avec --admin.
    if not admin or not sandboxed:
        confirm = input("\nExecute? [y/N]: ").strip().lower()
        if confirm != "y":
            print("  Refused by user.")
            elapsed = time.perf_counter() - t0
            existing = state.get("node_timings", {})
            return {
                "script_output": "REFUSED BY USER",
                "script_rc": 1,
                "status": "error",
                "failure_reason": "User refused to execute the script.",
                "node_timings": {**existing, "run_script": elapsed},
            }

    fd, script_path = tempfile.mkstemp(suffix=".sh", prefix="atodo_")
    combined = ""
    rc = 1
    try:
        with os.fdopen(fd, "w") as f:
            f.write(script)
        os.chmod(script_path, 0o755)

        if sandboxed:
            # Lève SandboxError si l'isolation est impossible : on n'exécute pas en clair.
            argv = sandbox.wrap(
                ["bash", sandbox.SCRIPT_PATH_INSIDE], cwd,
                network=network, script_file=script_path,
            )
        else:
            argv = ["bash", script_path]

        print("\n🚀 Executing...\n")
        result = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=300,
        )

        stdout = result.stdout.strip()
        stderr = result.stderr.strip()
        rc = result.returncode

        combined = stdout
        if stderr:
            combined += ("\n" if combined else "") + "STDERR:\n" + stderr

        output_lines = combined.splitlines()
        for line in output_lines[:60]:
            print(f"  {line}")
        if len(output_lines) > 60:
            print(f"  ... ({len(output_lines) - 60} more lines)")

        icon = "✅" if rc == 0 else "❌"
        print(f"\n  {icon} Exit code: {rc}")

    except sandbox.SandboxError as e:
        combined = f"SANDBOX ERROR (script not executed): {e}"
        rc = 126
        print(f"  🛑 {combined}")
    except subprocess.TimeoutExpired:
        combined = "TIMEOUT: Script exceeded 5 minutes"
        rc = 124
        print(f"  ⏱️  {combined}")
    finally:
        try:
            os.unlink(script_path)
        except Exception:
            pass

    elapsed = time.perf_counter() - t0
    existing = state.get("node_timings", {})
    return {
        "script_output": combined,
        "script_rc": rc,
        "node_timings": {**existing, "run_script": elapsed},
    }
