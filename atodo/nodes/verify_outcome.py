import time

from atodo.nodes.knowledge import extract_error
from atodo.state import AgentState
from atodo.tools.llm import get_llm, invoke_structured
from atodo.tools.schemas import VerifyOutput


def verify_outcome(state: AgentState) -> dict:
    t0 = time.perf_counter()
    print("\n🔎 Verifying outcome...")

    rc = state["script_rc"]
    output = state.get("script_output", "")

    llm = get_llm(state["model"])
    prompt = (
        f"Task: {state['prompt']}\n\n"
        f"Script exit code: {rc}\n\n"
        f"Script output:\n{output[:2500]}\n\n"
        "Was the PRIMARY goal of the task accomplished?\n"
        "- A zero exit code is a strong success signal.\n"
        "- A non-zero exit code is a strong failure signal.\n"
        "- Focus on whether the main objective was achieved, not minor warnings.\n"
        "- If the directory/file was empty but the task was just to list it, that is SUCCESS.\n"
        "- If the task asked for a cross-check and one math tool failed, or maxima-calc and sage-calc\n"
        "  results DISAGREE, that is a FAILURE even with exit code 0.\n"
        "- Files written only under /tmp are lost after the run: if the task asked for a file, it must be\n"
        "  in the working directory, otherwise that is a FAILURE."
    )

    data = invoke_structured(llm, prompt, VerifyOutput)
    success = data.get("success", False)

    # Règle dure, hors du LLM : un script qui sort en erreur n'est jamais une réussite.
    # (Observé : le modèle a validé un échec rc=1 en inventant un résultat.)
    if rc != 0 and success:
        success = False
        data["confidence"] = "high"
        data["failure_reason"] = (
            f"Script exited with code {rc}; a failed script cannot be a success. "
            f"Fix the error shown in the output. (Verifier had said: {data.get('assessment', '')[:300]})"
        )
    confidence = data.get("confidence", "?")
    assessment = data.get("assessment", "")
    print(f"  {'✅ Success' if success else '❌ Failed'} [{confidence}]: {assessment}")

    elapsed = time.perf_counter() - t0
    existing = state.get("node_timings", {})

    if success:
        return {
            "status": "done",
            "failure_reason": "",
            "confidence": confidence,
            "node_timings": {**existing, "verify_outcome": elapsed},
        }

    reason = data.get("failure_reason") or assessment
    # Seule une vraie erreur d'exécution sert au hub : ni refus de l'utilisateur, ni timeout, ni rc 0.
    refused = output == "REFUSED BY USER"
    message = extract_error(output) if rc not in (0, 124) and not refused else None

    return {
        "status": "error",
        "failure_reason": reason,
        "confidence": confidence,
        "pending_error": {"message": message, "reason": reason} if message else {},
        "node_timings": {**existing, "verify_outcome": elapsed},
    }
