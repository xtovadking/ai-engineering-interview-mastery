async def diagnose_checkpoint(graph,authorized_context):
    """Pass sanitized workflow state plus trusted observations, not raw traces."""
    state=graph if isinstance(graph,dict) else {}
    if state.get("effect_committed") and not state.get("checkpoint_committed"):return "reconcile_committed_effect"
    if state.get("phase")=="awaiting_review":return "await_authorized_review"
    if state.get("calls",0)>=state.get("max_calls",3):return "tool_budget_exhausted"
    return "inspect_authorized_checkpoint"
