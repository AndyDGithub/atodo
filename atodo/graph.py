from langgraph.graph import StateGraph, END

from atodo.state import AgentState
from atodo.nodes.audit import audit_system
from atodo.nodes.generate import generate_script
from atodo.nodes.knowledge import record_resolution, research_knowledge
from atodo.nodes.run_script import run_script
from atodo.nodes.verify_outcome import verify_outcome
from atodo.nodes.finalize import finalize


def _route_after_finalize(state: AgentState) -> str:
    if state["status"] == "done":
        return "record_resolution"
    if state["global_iteration"] >= state["global_max_iterations"]:
        print(f"\n⛔ Reached maximum iterations ({state['global_max_iterations']}). Stopping.")
        return END
    remaining = state["global_max_iterations"] - state["global_iteration"]
    print(f"\n🔄 Retrying with new script... ({remaining} attempt(s) left)")
    return "research_knowledge"


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("audit_system", audit_system)
    graph.add_node("research_knowledge", research_knowledge)
    graph.add_node("record_resolution", record_resolution)
    graph.add_node("generate_script", generate_script)
    graph.add_node("run_script", run_script)
    graph.add_node("verify_outcome", verify_outcome)
    graph.add_node("finalize", finalize)

    graph.set_entry_point("audit_system")
    graph.add_edge("audit_system", "research_knowledge")
    graph.add_edge("research_knowledge", "generate_script")
    graph.add_edge("generate_script", "run_script")
    graph.add_edge("run_script", "verify_outcome")
    graph.add_edge("verify_outcome", "finalize")

    graph.add_conditional_edges(
        "finalize",
        _route_after_finalize,
        {"research_knowledge": "research_knowledge", "record_resolution": "record_resolution", END: END},
    )
    graph.add_edge("record_resolution", END)

    return graph.compile()
