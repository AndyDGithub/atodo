"""Échanges avec le hub : chercher avant de générer, enregistrer une erreur corrigée."""

import platform
import re

from langchain_core.messages import HumanMessage, ToolMessage

from atodo.state import AgentState
from atodo.tools.hub import READ_TOOLS, Hub, HubError, get_hub, redact
from atodo.tools.llm import get_llm, supports_tools

MAX_FICHE = 2000      # caractères par fiche
MAX_KNOWLEDGE = 6000  # total injecté dans le prompt
MAX_ROUNDS = 3        # tours d'appels d'outils du modèle
MAX_CALLS = 6         # appels au total

_ERROR_LINE = re.compile(
    r"error|fatal|failed|failure|exception|not found|no such|denied|cannot|unable|"
    r"erreur|échec|introuvable|refusé|impossible", re.I)
_SCRIPT_PREFIX = re.compile(r"^/tmp/atodo_\w+\.sh: (?:line|ligne) \d+ ?: ")


def extract_error(output: str) -> str | None:
    """Dernière ligne d'erreur, stderr d'abord. None si rien ne ressemble à une erreur."""
    stdout, _, stderr = output.partition("STDERR:\n")
    for part in (stderr, stdout):
        for line in reversed(part.splitlines()):
            # Le nom temporaire du script change à chaque fois : il empêcherait de reconnaître l'erreur.
            line = _SCRIPT_PREFIX.sub("", line.strip())
            if line and _ERROR_LINE.search(line):
                return redact(line)[:1000]
    return None


def _fiche(hub: Hub, slug: str) -> str:
    text, _ = hub.call("get-fiche", {"slug": slug})
    return f"[{slug}]\n{text[:MAX_FICHE]}"


def _search(hub: Hub, query: str) -> dict[str, str]:
    _, data = hub.call("search-knowledge", {"query": redact(query)[:500], "limit": 5})
    return {r["slug"]: _fiche(hub, r["slug"]) for r in data.get("results", [])[:2]}


def _explore(hub: Hub, state: AgentState, found: dict[str, str]) -> None:
    """Laisse le modèle chercher lui-même, en lecture seule et avec un nombre d'appels borné."""
    llm = get_llm(state["model"]).bind_tools(hub.read_tools())
    messages = [HumanMessage(
        "You are preparing a bash script for the task below. You can look things up in a knowledge base "
        "(mostly in French) with the tools. Only search if something specific is missing; "
        "otherwise answer DONE. Never put passwords or tokens in a query.\n\n"
        f"Task: {state['prompt']}\n"
        f"Previous failure: {state.get('failure_reason') or 'none'}\n"
        f"Already retrieved: {', '.join(found) or 'nothing'}")]
    calls = 0
    for _ in range(MAX_ROUNDS):
        reply = llm.invoke(messages)
        if not reply.tool_calls:
            return
        messages.append(reply)
        for call in reply.tool_calls:
            calls += 1
            name, args = call["name"], call["args"]
            if calls > MAX_CALLS:
                text = "Call limit reached."
            elif name not in READ_TOOLS:  # un modèle peut inventer un nom d'outil
                text = "Unknown tool."
            else:
                try:
                    args = {k: redact(v)[:500] if isinstance(v, str) else v for k, v in args.items()}
                    print(f"  🔧 {name} {args}")
                    text = hub.call(name, args)[0][:MAX_FICHE]
                    if name == "get-fiche":
                        found.setdefault(args["slug"], f"[{args['slug']}]\n{text}")
                except HubError as e:
                    text = f"Error: {e}"
            messages.append(ToolMessage(text, tool_call_id=call["id"]))
        if calls >= MAX_CALLS:
            return


def research_knowledge(state: AgentState) -> dict:
    """Avant chaque génération : fiches utiles à la tâche, ou à l'erreur du tour précédent."""
    hub = get_hub()
    if hub is None:
        return {}
    print("\n📚 Searching the hub...")
    found: dict[str, str] = {}
    pending = state.get("pending_error") or {}

    try:
        if pending:
            # Sans solution, record-resolution ne crée rien : il dit si l'erreur est connue et la compte.
            _, data = hub.call("record-resolution", {"error_message": pending["message"]})
            if data.get("status") == "known" and data.get("fiche"):
                pending = {**pending, "known": True}
                fiche = data["fiche"]
                found[fiche["slug"]] = f"[{fiche['slug']}]\n{fiche['body'][:MAX_FICHE]}"
            else:
                found = {s["slug"]: _fiche(hub, s["slug"]) for s in data.get("suggestions", [])[:2]}
        else:
            found = _search(hub, state["prompt"])
    except HubError as e:
        print(f"  ⚠️  Hub: {e}")

    try:
        if supports_tools(state["model"]):
            _explore(hub, state, found)
    except Exception as e:  # la recherche est un bonus : elle ne doit jamais arrêter la tâche
        print(f"  ⚠️  Model-driven search skipped: {type(e).__name__}")

    print(f"  Fiches: {', '.join(found) or 'none'}")
    # En cas de nouvel essai, les fiches liées à l'erreur passent avant celles du premier tour.
    merged = "\n\n".join(found.values())
    if pending and state.get("knowledge"):
        merged += "\n\n" + state["knowledge"]
    return {"knowledge": merged[:MAX_KNOWLEDGE], "pending_error": pending}


def record_resolution(state: AgentState) -> dict:
    """Après un succès obtenu au 2e essai ou plus : enregistre l'erreur et le script qui l'a corrigée."""
    hub, pending = get_hub(), state.get("pending_error") or {}
    # Preuve exigée : code retour 0 et vérification non hésitante. Une erreur déjà connue a déjà été comptée.
    if not hub or not pending or pending.get("known") or state["script_rc"] != 0 or state.get("confidence") == "low":
        return {}
    script = redact(state["script"])
    if len(script) > 8000:
        print("\n📚 Script too long to be a useful solution, not recorded.")
        return {}
    try:
        _, data = hub.call("record-resolution", {
            "error_message": pending["message"],
            "title": pending["message"][:200],
            "cause": redact(pending["reason"])[:2000] or "Non identifiée.",
            "solution": ("Enregistré automatiquement par atodo, à relire.\n\n"
                         f"Tâche : {redact(state['prompt'])[:500]}\n\nScript qui a fonctionné :\n\n```bash\n{script}\n```"),
            "context": {"tool": "atodo", "model": state["model"], "os": platform.system()},
            "tags": ["atodo", "a-relire"],
            "verification": "executed",
        })
        print(f"\n📚 Hub: resolution {data.get('status')} → {(data.get('fiche') or {}).get('slug')}")
    except HubError as e:
        print(f"\n📚 Resolution not recorded: {e}")
    return {}
