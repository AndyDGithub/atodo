"""Isolation des commandes générées par le LLM avec bubblewrap (bwrap).

Pourquoi : un script produit par un modèle peut être manipulé (injection de prompt via une
fiche, un README, une page web…). Sans isolation il a tous les droits de l'utilisateur :
lire ~/.ssh ou le token du hub et l'envoyer avec curl, piloter docker (= root), etc.

Choix de bwrap plutôt que Docker : pas de démon root, pas besoin du groupe docker
(équivalent root), démarrage instantané. C'est aussi ce qu'utilise Claude Code.

Ce que voit un script isolé :
  - /usr, /etc, /opt en lecture seule (les outils système marchent) ;
  - le dossier de travail en lecture/écriture, au même chemin qu'à l'extérieur ;
  - /tmp, /home, /run vides et jetables → ni ~/.ssh, ni ~/.config/atodo, ni socket docker ;
  - pas de réseau, sauf si network=True ;
  - pas de sudo (bwrap active no_new_privs).
"""

import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

# Chemin du script à l'intérieur du bac à sable (la racine y est un tmpfs vide).
SCRIPT_PATH_INSIDE = "/atodo/script.sh"
_BIN_INSIDE = "/atodo/bin"
# Outils de calcul exposés au script (eux-mêmes isolés une seconde fois, voir ~/.local/bin/cas-calc).
_CALC_TOOLS = ("sage-calc", "maxima-calc")

# Dossiers du home qui ne doivent jamais devenir le dossier de travail (secrets).
_SENSITIVE = (".ssh", ".gnupg", ".config", ".claude", ".local/share", ".mozilla", ".password-store")

MEMORY_MAX = "4G"
TASKS_MAX = "512"


class SandboxError(RuntimeError):
    """Isolation impossible : on refuse d'exécuter plutôt que de lancer sans protection."""


def check_available() -> None:
    """Vérifie que bwrap existe et peut créer un bac à sable (user namespaces actifs)."""
    if shutil.which("bwrap") is None:
        raise SandboxError("bubblewrap (bwrap) est introuvable. Installe-le : sudo pacman -S bubblewrap")
    probe = subprocess.run(
        ["bwrap", "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
         "--symlink", "usr/lib", "/lib64", "--proc", "/proc", "--dev", "/dev",
         "--unshare-all", "true"],
        capture_output=True, text=True, timeout=10,
    )
    if probe.returncode != 0:
        raise SandboxError(f"bwrap ne peut pas créer de bac à sable : {probe.stderr.strip() or probe.returncode}")


def check_working_dir(path: str) -> str:
    """Renvoie le chemin réel du dossier de travail, ou lève SandboxError s'il exposerait des secrets.

    Le dossier de travail est monté en écriture : si c'était le home (ou un parent), tout le
    home redeviendrait visible et l'isolation ne servirait à rien.
    """
    real = os.path.realpath(path)
    home = os.path.realpath(Path.home())
    if real == "/" or real == home or home.startswith(real.rstrip("/") + os.sep):
        raise SandboxError(
            f"Dossier de travail refusé : {real} contient tout ton home ({home}).\n"
            "   Lance atodo depuis un dossier de projet, ou passe --dir <dossier_du_projet>."
        )
    for sub in _SENSITIVE:
        secret = os.path.join(home, sub)
        if real == secret or real.startswith(secret + os.sep):
            raise SandboxError(f"Dossier de travail refusé : {real} est dans {secret} (données sensibles).")
    return real


@lru_cache(maxsize=1)
def _systemd_scope_available() -> bool:
    """Un scope systemd --user permet de limiter mémoire et nombre de processus (fork bomb)."""
    if shutil.which("systemd-run") is None:
        return False
    try:
        r = subprocess.run(["systemctl", "--user", "show-environment"], capture_output=True, timeout=5)
        return r.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def resource_limits_active() -> bool:
    return _systemd_scope_available()


def wrap(
    command: list[str],
    working_dir: str,
    *,
    network: bool = False,
    script_file: str | None = None,
) -> list[str]:
    """Construit la ligne de commande qui exécute `command` dans le bac à sable.

    script_file : fichier hôte monté en lecture seule sur SCRIPT_PATH_INSIDE.
    Lève SandboxError si le dossier de travail est refusé.
    """
    wd = check_working_dir(working_dir)

    argv = [
        "bwrap",
        "--ro-bind", "/usr", "/usr",
        "--ro-bind", "/etc", "/etc",          # resolv.conf, certificats, ld.so.cache
        "--ro-bind-try", "/opt", "/opt",
        "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/bin", "/sbin",
        "--symlink", "usr/lib", "/lib",
        "--symlink", "usr/lib", "/lib64",
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
        "--tmpfs", "/home",                   # home caché…
        "--tmpfs", "/run",                    # …ainsi que les sockets (docker, dbus)
        "--bind", wd, wd,                     # …sauf le dossier de travail (monté après, donc visible)
        "--chdir", wd,
        "--unshare-all",                      # réseau, PID, IPC, UTS, cgroup coupés
        "--die-with-parent",                  # si atodo meurt/timeout, tout le bac à sable meurt
        "--new-session",                      # empêche l'injection de frappes dans le terminal (TIOCSTI)
        "--clearenv",                         # aucune variable héritée (tokens, SSH_AUTH_SOCK…)
        "--setenv", "PATH", f"{_BIN_INSIDE}:/usr/local/bin:/usr/bin",
        "--setenv", "HOME", "/tmp",
        "--setenv", "LANG", os.environ.get("LANG", "C.UTF-8"),
        "--setenv", "TERM", "dumb",
        "--setenv", "ATODO_SANDBOX", "1",
    ]
    if network:
        argv.append("--share-net")
    if script_file is not None:
        argv += ["--ro-bind", script_file, SCRIPT_PATH_INSIDE]
    for tool in _CALC_TOOLS:
        host = shutil.which(tool)
        if host:
            argv += ["--ro-bind", os.path.realpath(host), f"{_BIN_INSIDE}/{tool}"]

    argv += ["--", *command]

    if _systemd_scope_available():
        argv = ["systemd-run", "--user", "--scope", "--quiet",
                "-p", f"MemoryMax={MEMORY_MAX}", "-p", f"TasksMax={TASKS_MAX}", "--", *argv]
    return argv
