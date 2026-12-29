# Mock Round 5: Production System Design, MLOps, and LLMOps

Duration: 60 minutes. Difficulty: Advanced. Maximum 100 points.

120,000 daily tickets, 12x peak, 25% generation; classification and asynchronous draft

## Task 1 — Requirements and Capacity Estimation

1.39/s mean, 16.67/s peak, 4.17 drafts/s peak if mix constant; 1.8/s planned effective per replica; three active plus one spare, four provisioned. Assumptions illustrative; burst, tokens, concurrency, limits, load test.

Follow-up and expected response: What if input length doubles? Rebenchmark token throughput/memory/latency, cannot assume same request capacity.

## Task 2 — Enterprise Architecture and Failure Isolation

Authenticated FastAPI, separate classification and generation queues/workers, PostgreSQL authoritative durable state, scoped pgvector, Redis optional cache, guarded provider/MCP, idempotency, bounded queues, human approval, telemetry; degrade safely and preserve authoritative outcomes.

Follow-up and expected response: What if Redis unavailable? Bypass optional cache with limits, retain PostgreSQL source of truth; cache-role dependent.

## Task 3 — Design a Governed Release Pipeline

Immutable artifacts with versioned dependencies/model/prompt/index/policy; offline representative quality, security, regression, latency/cost, approved release; shadow/canary only within governance; monitored rollback compatible releases, retain current authorization, no unapproved external actions.

Follow-up and expected response: Does rollback to prior model alone suffice? No; align compatible prompt/index/policy/contracts and migrations.

## Task 4 — Diagnose Production Degradation

Contain with bounded admission/queue concurrency and safe review; compare stage traces, input length, token usage, retrieval/context, worker saturation, provider latency, release diff; establish cause with controlled comparisons, validate compatible rollback or fix, track quality/cost/backlog and communicate.

Follow-up and expected response: Should more workers always be added? No; shared downstream limits may amplify saturation and retries.
