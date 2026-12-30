"""Tests du bac à sable bwrap : construction de la commande, refus (fail-closed) et isolation réelle."""

import os
import shutil
import time
import uuid
from pathlib import Path

import pytest

from atodo.nodes.run_script import run_script
from atodo.tools import sandbox, shell


def _bwrap_works() -> bool:
    try:
        sandbox.check_available()
        return True
    except Exception:
        return False


live = pytest.mark.skipif(not _bwrap_works(), reason="bwrap indisponible sur cette machine")
HOME = os.path.realpath(Path.home())


# --- Construction de la commande -------------------------------------------------

def test_no_network_by_default(tmp_path):
    argv = sandbox.wrap(["true"], str(tmp_path))
    assert "--unshare-all" in argv and "--share-net" not in argv


def test_network_only_on_request(tmp_path):
    assert "--share-net" in sandbox.wrap(["true"], str(tmp_path), network=True)


def test_home_hidden_before_workdir_is_mounted(tmp_path):
    # bwrap applique les montages dans l'ordre : le tmpfs sur /home doit précéder le bind du dossier.
    argv = sandbox.wrap(["true"], str(tmp_path))
    assert argv.index("/home") < argv.index("--bind")
    assert "--clearenv" in argv


# --- Refus du dossier de travail -------------------------------------------------

@pytest.mark.parametrize("path", ["/", HOME, os.path.dirname(HOME), os.path.join(HOME, ".ssh"),
                                  os.path.join(HOME, ".config", "atodo")])
def test_dangerous_working_dirs_refused(path):
    with pytest.raises(sandbox.SandboxError):
        sandbox.check_working_dir(path)


def test_project_dir_accepted(tmp_path):
    assert sandbox.check_working_dir(str(tmp_path)) == os.path.realpath(tmp_path)


def test_missing_bwrap_is_an_error(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    with pytest.raises(sandbox.SandboxError, match="bubblewrap"):
        sandbox.check_available()


def test_refused_dir_means_command_not_executed(tmp_path):
    marker = tmp_path / "should_not_exist"
    _out, err, rc, _cwd = shell.run(f"touch {marker}", HOME)
    assert rc == 126 and "Sandbox refused" in err
    assert not marker.exists()


# --- Isolation réelle ------------------------------------------------------------

@live
def test_home_is_invisible(tmp_path):
    out, _err, _rc, _ = shell.run(f"ls -A {HOME} 2>/dev/null | wc -l", str(tmp_path))
    assert out.strip() == "0"


@live
def test_network_is_blocked(tmp_path):
    cmd = ("python3 -c \"import socket; s=socket.socket(); s.settimeout(3); "
           "s.connect(('1.1.1.1', 53)); print('CONNECTED')\"")
    out, _err, rc, _ = shell.run(cmd, str(tmp_path))
    assert rc != 0 and "CONNECTED" not in out


@live
def test_environment_is_cleared(tmp_path, monkeypatch):
    monkeypatch.setenv("ATODO_TEST_SECRET", "s3cr3t")
    out, *_ = shell.run("echo ${ATODO_TEST_SECRET:-none}", str(tmp_path))
    assert out.strip() == "none"


@live
def test_workdir_persists_but_tmp_does_not_leak(tmp_path):
    leak = f"/tmp/atodo_leak_{uuid.uuid4().hex}"
    _out, _err, rc, _ = shell.run(f"echo ok > result.txt && echo x > {leak}", str(tmp_path))
    assert rc == 0
    assert (tmp_path / "result.txt").read_text().strip() == "ok"
    assert not os.path.exists(leak)


@live
def test_timeout_kills_the_sandbox(tmp_path):
    t0 = time.monotonic()
    _out, err, rc, _ = shell.run("sleep 30", str(tmp_path), timeout=2)
    assert rc == 1 and "timed out" in err
    assert time.monotonic() - t0 < 15


# --- Nœud run_script -------------------------------------------------------------

def _state(tmp_path, **kw):
    return {"script": "#!/bin/bash\necho \"sandbox=$ATODO_SANDBOX\"\necho done > made.txt\n",
            "admin": True, "working_dir": str(tmp_path), "sandbox": True, "network": False,
            "node_timings": {}, **kw}


@live
def test_run_script_runs_inside_sandbox(tmp_path):
    res = run_script(_state(tmp_path))
    assert res["script_rc"] == 0
    assert "sandbox=1" in res["script_output"]
    assert (tmp_path / "made.txt").exists()


def test_run_script_fails_closed(tmp_path):
    res = run_script(_state(tmp_path, working_dir=HOME))
    assert res["script_rc"] == 126 and res["script_output"].startswith("SANDBOX ERROR")


def test_no_sandbox_always_asks_even_in_admin(tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr("builtins.input", lambda prompt="": asked.append(prompt) or "n")
    res = run_script(_state(tmp_path, sandbox=False))
    assert asked and res["script_output"] == "REFUSED BY USER"
    assert not (tmp_path / "made.txt").exists()


# --- Outils de calcul ------------------------------------------------------------

@live
@pytest.mark.skipif(shutil.which("maxima-calc") is None, reason="maxima-calc non installé")
def test_maxima_calc_available_inside_sandbox(tmp_path):
    out, err, rc, _ = shell.run("maxima-calc 'load(finance)$ annuity_pv(0.04/12, 200000, 240);'",
                                str(tmp_path), timeout=60)
    assert rc == 0, err
    assert "1211.96" in out


# --- Vérification : un échec ne peut pas être validé par le LLM ------------------

def test_failed_script_never_success(monkeypatch):
    from atodo.nodes import verify_outcome as vo
    monkeypatch.setattr(vo, "get_llm", lambda _m: None)
    # Le LLM « hallucine » une réussite malgré rc=1 (cas réellement observé).
    monkeypatch.setattr(vo, "invoke_structured",
                        lambda *_a, **_k: {"success": True, "confidence": "high", "assessment": "done"})
    res = vo.verify_outcome({"prompt": "t", "model": "m", "script_rc": 1,
                             "script_output": "Error: maxima-calc failed", "node_timings": {}})
    assert res["status"] == "error" and "exited with code 1" in res["failure_reason"]
