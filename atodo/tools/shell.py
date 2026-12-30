import os
import subprocess

from atodo.tools import sandbox


MAX_OUTPUT = 4000  # chars — truncate to avoid flooding the context
_DEFAULT_TIMEOUT = 60  # seconds — reduced from 120; long commands should be split


def run(
    command: str,
    cwd: str,
    timeout: int = _DEFAULT_TIMEOUT,
    *,
    sandboxed: bool = True,
    network: bool = False,
) -> tuple[str, str, int, str]:
    """Execute a shell command and return (stdout, stderr, returncode, new_cwd).

    cd is handled manually so directory changes persist across calls.
    sandboxed=True (défaut) : la commande tourne dans bwrap, sans réseau sauf network=True.
    Si l'isolation est impossible, la commande n'est PAS exécutée (rc 126).
    """
    cmd = command.strip()

    if cmd.startswith("cd "):
        target = cmd[3:].strip().strip('"').strip("'")
        if target == "-":
            return "", "cd -: not supported in atodo", 1, cwd
        new_cwd = os.path.normpath(os.path.join(cwd, os.path.expanduser(target)))
        if os.path.isdir(new_cwd):
            return f"Changed directory to {new_cwd}", "", 0, new_cwd
        return "", f"cd: {target}: No such file or directory", 1, cwd

    if sandboxed:
        try:
            argv = sandbox.wrap(["bash", "-c", cmd], cwd, network=network)
        except sandbox.SandboxError as e:
            # Fail-closed : on n'exécute jamais en clair si le bac à sable échoue.
            return "", f"Sandbox refused: {e}", 126, cwd
    else:
        argv = ["/bin/bash", "-c", cmd]

    try:
        result = subprocess.run(
            argv,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        stdout = _truncate(result.stdout)
        stderr = _truncate(result.stderr)
        return stdout, stderr, result.returncode, cwd
    except subprocess.TimeoutExpired:
        return "", f"Command timed out after {timeout}s: {cmd}", 1, cwd
    except Exception as e:
        return "", f"Error running command: {e}", 1, cwd


def _truncate(text: str) -> str:
    if len(text) <= MAX_OUTPUT:
        return text
    half = MAX_OUTPUT // 2
    return text[:half] + f"\n... [truncated {len(text) - MAX_OUTPUT} chars] ...\n" + text[-half:]
