from atodo.state import AgentState
from atodo.tools.llm import get_llm, invoke_llm


def finalize(state: AgentState) -> dict:
    iteration = state["global_iteration"]
    total = state["global_max_iterations"]
    final_status = "COMPLETED" if state["status"] == "done" else "FAILED"

    print(f"\n📝 Generating report (iteration {iteration + 1}/{total})...")
    llm = get_llm(state["model"])

    history_text = ""
    if state["iteration_history"]:
        history_text = (
            "\n## Previous failed attempts\n"
            + "\n".join(
                f"- Attempt {h['iteration']}: {h.get('failure_reason', 'N/A')}"
                for h in state["iteration_history"]
            )
        )

    prompt = (
        "Write a concise execution report for an automated task agent.\n\n"
        f"## Task\n{state['prompt']}\n\n"
        f"## Status: {final_status} (attempt {iteration + 1}/{total})"
        f"{history_text}\n\n"
        f"## Script output\n{state.get('script_output', '')[:1200]}\n\n"
        f"## Exit code: {state.get('script_rc', '?')}\n\n"
        "Write a markdown report (max 200 words) with:\n"
        "1. **Summary** — what was accomplished or what failed\n"
        "2. **Root cause** — if failed, why exactly\n"
        "3. **Next steps** — if failed, what to try differently\n"
    )

    report = invoke_llm(llm, prompt)

    print("\n" + "=" * 60)
    print(f"  atodo — {final_status} (iteration {iteration + 1}/{total})")
    print("=" * 60)
    print(report)
    print("=" * 60)

    new_history_entry = {
        "iteration": iteration + 1,
        "status": final_status,
        "summary": report[:400],
        "failure_reason": state.get("failure_reason", ""),
    }

    return {
        "final_report": report,
        "iteration_history": state["iteration_history"] + [new_history_entry],
        "global_iteration": iteration + 1,
    }
