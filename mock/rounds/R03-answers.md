# Mock Round 3: LLMs, Generative AI, and RAG

Duration: 50 minutes. Difficulty: Intermediate to advanced. Maximum 100 points.

Enterprise knowledge assistant responding to policy questions

## Task 1 — Design a Governed RAG Pipeline

Authenticate, resolve tenant/ACL and active revision; chunk/embed, scoped hybrid retrieve, rerank and bound evidence; generate structured draft; check citations and claim support; abstain/review with unavailable evidence. Version and trace release.

Follow-up and expected response: Why not fine-tune on policy updates? Retrieval supports changeable governed evidence and citations; fine-tuning changes behavior and is not an authoritative policy store.

## Task 2 — Evaluate Retrieval and Generation Separately

2 relevant in 5 => recall 50%, precision 40%; separately measure citation validity, claim support, abstention, quality and latency.

Follow-up and expected response: Does perfect recall establish answer correctness? No; context use and grounding still need evaluation.

## Task 3 — Validate Citation Identifiers

Use mock.solutions.citation_gate: nonempty list and subset of trusted provided IDs. This is not semantic support; check claims and current authorization before release.

Follow-up and expected response: Should model-supplied allowlist be trusted? No, derive from authorized supplied context.

## Task 4 — Diagnose Prompt Injection and Provider Failure

Treat retrieved text as untrusted; enforce ACL before context, trusted system policy, restrict tools, validate outputs, fail closed on unauthorized content; approved fallback with budgets only for eligible failures, no repeated unsafe action. Record trace metadata, not sensitive payload.

Follow-up and expected response: Will instruction delimiters alone stop injection? No; independent data and action controls required.
