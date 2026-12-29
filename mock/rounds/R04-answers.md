# Mock Round 4: Agentic AI, MCP, and Secure Orchestration

Duration: 50 minutes. Difficulty: Advanced. Maximum 100 points.

Agent inspects ticket and proposes escalation requiring approval

## Task 1 — Design a Recoverable Agent Workflow

Resolve scope, read, plan, validate proposal, checkpoint wait, record decision, reauthorize, execute via idempotent mutation service, verify completion or review. Limit steps/tool calls/deadline; reject/timeout terminates.

Follow-up and expected response: Why persist before waiting? Resume after interruption; do not rely on model memory.

## Task 2 — Define and Authorize an MCP Tool

Use mock.solutions.TicketStatusArgs and authorize_status. Strict schema, forbid extras; trust authenticated principal and current resource-specific permission; MCP adapter passes scoped lookup and minimal output.

Follow-up and expected response: Does tool discovery authorize invocation? No; capability metadata independent of authorization.

## Task 3 — Recover an Uncertain External Operation

Stable operation ID with durable proposal/approval/key; reconcile via provider idempotency or status; confirmed success record atomically; proven nonexecution retry same key if valid; uncertain outcome quarantine/review. Never promise exactly-once across uncoordinated systems.

Follow-up and expected response: What if provider supports neither status nor idempotency? Do not blindly retry; manual reconciliation.

## Task 4 — Investigate an Agent Execution Loop

Inspect state, normalized argument/action signatures and tool results; bound attempts; stop on no progress; use deterministic escalation or review. Do not increase limits blindly; test repeating calls and terminal transitions.

Follow-up and expected response: Should repeated tool calls always be blocked? No; legitimate polling needs explicit rate, deadline, state progress and bounds.
