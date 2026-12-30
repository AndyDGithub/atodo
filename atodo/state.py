from typing import TypedDict


class AgentState(TypedDict):
    # Input
    prompt: str
    admin: bool
    model: str
    working_dir: str
    sandbox: bool         # exécuter scripts et sondes dans bwrap (défaut True)
    network: bool         # réseau autorisé dans le bac à sable (défaut False)

    # Phase: audit
    system_context: str

    # Phase: knowledge (hub)
    knowledge: str        # fiches retrieved for the prompt
    pending_error: dict   # last real error: {message, reason, known}
    confidence: str       # verifier confidence

    # Phase: generate
    script: str

    # Phase: execute
    script_output: str
    script_rc: int

    # Terminal
    status: str          # "running" | "done" | "error"
    failure_reason: str  # injected into next generate iteration

    # Global retry loop
    global_iteration: int
    global_max_iterations: int
    iteration_history: list[dict]

    # Instrumentation
    node_timings: dict
