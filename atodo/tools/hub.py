"""Client du hub de connaissances (serveur MCP). Facultatif : sans token ou hors ligne, atodo continue sans lui."""

import asyncio
import os
import re
import stat
from pathlib import Path
from urllib.parse import urlparse

DEFAULT_URL = "https://beta-api.andy-montaru.fr/mcp/hub"
TOKEN_FILE = Path.home() / ".config" / "atodo" / "hub_token"
# Le modèle ne reçoit que ces outils : il ne peut rien écrire dans le hub de lui-même.
READ_TOOLS = ("search-knowledge", "get-fiche")
TIMEOUT = 20  # secondes, par appel

_SECRETS = [
    (re.compile(r"-----BEGIN [^-]*PRIVATE KEY-----.*?(-----END [^-]*-----|\Z)", re.S), "[masqué]"),
    (re.compile(r"(?i)\b(bearer|basic)\s+[\w.+/=|~-]{8,}"), r"\1 [masqué]"),
    (re.compile(r"(\w+://[^\s:/@]*):[^\s@/]+@"), r"\1:[masqué]@"),
    # cle=valeur, "cle": "valeur", --password valeur
    (re.compile(r"(?i)([\w-]*(?:passw(?:or)?d|passwd|secret|token|api[_-]?key|access[_-]?key)[\w-]*[\"']?(?:\s*[:=]\s*|\s+))"
                r"(\"[^\"\n]*\"|'[^'\n]*'|[^\s\"',;]+)"), r"\1[masqué]"),
    (re.compile(r"\b(?:sk-|gh[pousr]_|github_pat_|glpat-|AKIA|xox[abpr]-)[\w-]{8,}"), "[masqué]"),
    (re.compile(r"\b\d+\|[A-Za-z0-9]{30,}\b"), "[masqué]"),  # token Sanctum
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), "[email]"),
]


class HubError(Exception):
    """Message lisible, sans token ni trace réseau."""


def redact(text: str) -> str:
    """Retire secrets, e-mails et chemin personnel avant tout envoi au hub."""
    for pattern, replacement in _SECRETS:
        text = pattern.sub(replacement, text)
    return text.replace(str(Path.home()), "~")


def _load_token() -> str | None:
    # pop : les scripts générés héritent de l'environnement, ils ne doivent pas y trouver le token.
    token = os.environ.pop("ATODO_HUB_TOKEN", "").strip()
    if token:
        return token
    if not TOKEN_FILE.is_file():
        return None
    if stat.S_IMODE(TOKEN_FILE.stat().st_mode) & 0o077:
        raise HubError(f"{TOKEN_FILE} est lisible par d'autres comptes : chmod 600 {TOKEN_FILE}")
    return TOKEN_FILE.read_text().strip() or None


def _root_cause(error: BaseException) -> BaseException:
    while isinstance(error, BaseExceptionGroup):
        error = error.exceptions[0]
    return error


class Hub:
    def __init__(self, url: str, token: str):
        parsed = urlparse(url)
        local = parsed.hostname in ("localhost", "127.0.0.1", "::1")
        if parsed.scheme != "https" and not (parsed.scheme == "http" and local):
            raise HubError("l'URL du hub doit être en https (le token partirait en clair)")

        from langchain_mcp_adapters.client import MultiServerMCPClient

        self._client = MultiServerMCPClient({
            "hub": {"transport": "streamable_http", "url": url, "headers": {"Authorization": f"Bearer {token}"}},
        })
        self._tools = {t.name: t for t in self._run(self._client.get_tools())}

    @staticmethod
    def _run(coro):
        # L'adaptateur est asynchrone, le graphe non. Un asyncio.run par appel est sûr ici :
        # l'adaptateur ouvre une session par appel, rien n'est partagé entre deux boucles.
        try:
            return asyncio.run(asyncio.wait_for(coro, TIMEOUT))
        except TimeoutError:
            raise HubError(f"pas de réponse en {TIMEOUT} s") from None
        except Exception as e:
            cause = _root_cause(e)
            status = getattr(getattr(cause, "response", None), "status_code", None)
            detail = {401: "token refusé ou expiré", 403: "accès refusé", 429: "trop de requêtes"}.get(status)
            raise HubError(detail or (f"HTTP {status}" if status else type(cause).__name__)) from None

    def read_tools(self) -> list:
        return [self._tools[n] for n in READ_TOOLS if n in self._tools]

    def call(self, name: str, args: dict) -> tuple[str, dict]:
        """Appelle un outil ; renvoie (texte, données structurées)."""
        if name not in self._tools:
            raise HubError(f"outil « {name} » absent du hub")
        message = self._run(self._tools[name].ainvoke(
            {"type": "tool_call", "id": "atodo", "name": name, "args": args}))
        text = message.text if isinstance(message.text, str) else message.text()
        if message.status == "error":
            raise HubError(text[:200])
        return text, (message.artifact or {}).get("structured_content") or {}


_hub: Hub | None = None


def connect(enabled: bool = True) -> None:
    """À appeler une fois au démarrage, avant toute commande shell. N'échoue jamais."""
    global _hub
    _hub = None
    try:
        token = _load_token()  # toujours lu, pour retirer la variable d'environnement même avec --no-hub
        if not enabled:
            return
        if not token:
            print("📚 Hub: no token, running without it (see README).")
            return
        _hub = Hub(os.environ.get("ATODO_HUB_URL", DEFAULT_URL), token)
        print("📚 Hub: connected")
    except HubError as e:
        print(f"📚 Hub unavailable ({e}), running without it.")
    except Exception as e:
        print(f"📚 Hub unavailable ({type(e).__name__}), running without it.")


def get_hub() -> Hub | None:
    return _hub
