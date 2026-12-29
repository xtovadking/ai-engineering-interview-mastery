"""Create original mock candidate sheets, answer keys and scorecards."""
from pathlib import Path
import csv, json

# Task-specific marks are independent of the generic six-competency P.4 rubric.
# These practice tasks do not increase the chapter bank/challenge/design counts.
rounds = [
(1,"Python, SQL, and Machine Learning",45,"Foundational to intermediate",
"Enterprise incident stream, urgency scoring, workload prioritization",[
(15,35,"Python Streaming Algorithm","Implement ordered tenant alert stream: third event within rolling 60 seconds, alert only on threshold crossing.",
"Use mock.solutions.rolling_alerts; (t-window,t] convention, evict expired events from a global deque and maintain tenant Counter. Average O(n), memory active events plus alerts; example [(20,'A'),(82,'A')].",
"Out-of-order arrivals? Bounded event-time buffering, late-event policy and watermarks.",
[("Correct eviction and threshold crossing",15),("Tenant isolation and order validation",10),("Complexity and boundary reasoning",10)]),
(10,20,"SQL Analytical Query","Retrieve two highest-priority predictions per team for the authorized tenant, frozen model version and threshold.",
"Use mock.solutions.SQL. Filter authorization/version/threshold before ROW_NUMBER; probability descending, ticket_id tie-break; select rn <= 2. Bind parameters at database interface.",
"Why ticket_id ordering? Deterministic ties.",
[("Scope/threshold before ranking",8),("Correct partition and top two",8),("Tie and binding explanation",4)]),
(10,25,"Detecting Machine Learning Data Leakage","99% validation accuracy but poor deployment; training features resolution time and eventual supervisor escalation. Diagnose.",
"Remove future information; rebuild point-in-time features; chronological or appropriately grouped splits; fit transformations on train only; independent holdout.",
"Does random splitting guarantee no leakage? No; related, repeated, time-dependent data may leak.",
[("Identify leakage",10),("Point-in-time and splits",10),("Preprocessing and held-out test",5)]),
(10,20,"Threshold Selection and Business Requirements","Threshold A precision 75%, recall 90%; B precision 83.3%, recall 80%; required recall >=85%. Choose.",
"A satisfies mandatory recall; quantify false positives/review costs; select using validation data, freeze before test.",
"Where select threshold? Validation or OOF predictions, then independent test.",
[("Correct choice",8),("Trade-off and costs",7),("Independent threshold validation",5)])]),
(2,"Deep Learning and Transformer Foundations",50,"Intermediate to advanced",
"Neural classifiers and transformer architectures for enterprise support",[
(15,30,"Neural Network Training Diagnosis","Training loss decreases while validation loss rises after fifth epoch. Explain and correct.",
"Likely overfit; early stop, regularize, adjust capacity, diversity and distribution; restore best validated checkpoint.",
"Both losses high? Underfit, learning rate, labels, preprocessing, implementation.",
[("Diagnosis",10),("Corrective actions",10),("Validation and checkpoint reasoning",10)]),
(15,30,"Numerically Stable Masked Softmax","Implement NumPy 2D finite-score masked softmax; all-masked rows zero.",
"Use mock.solutions.masked_softmax, mask before exponentiation, subtract permitted max, safe divide, all-masked zero; [[.5,.5,0],[0,0,0]].",
"Why mask? Padding and future tokens.",
[("Stable normalization",10),("Mask and all-masked behavior",15),("Numerical/boundary tests",5)]),
(10,20,"Comparing Transformer Architectures","Select architectural starting points for classification, summarization, autoregressive generation.",
"Encoder; encoder-decoder or decoder-only; decoder-only respectively. Evaluate quality, latency, memory, constraints.",
"Can decoder-only classify? Yes, via prompts, constrained outputs or adapted classification.",
[("Appropriate choices",12),("Trade-offs and alternatives",8)]),
(10,20,"Comparing Neural Model Deployment Candidates","Baseline macro F1 .88, p95 35 ms, memory 400 MB; transformer .90, 140 ms, 1.8 GB. Both meet quality floor; latency-sensitive.",
"Baseline reasonable initial choice; transformer when additional accuracy measurable; validated routing. Illustrative not measured.",
"What further evidence? Representative load, category quality, calibration, failures, concurrency, cost.",
[("Recommendation grounded in requirements",8),("Quality/resource trade-offs",7),("Additional validation",5)])]),
(3,"LLMs, Generative AI, and RAG",50,"Intermediate to advanced",
"Enterprise knowledge assistant responding to policy questions",[
(15,30,"Design a Governed RAG Pipeline","Design an enterprise policy assistant using scoped documents with revisions and citations; handle no evidence.",
"Authenticate, resolve tenant/ACL and active revision; chunk/embed, scoped hybrid retrieve, rerank and bound evidence; generate structured draft; check citations and claim support; abstain/review with unavailable evidence. Version and trace release.",
"Why not fine-tune on policy updates? Retrieval supports changeable governed evidence and citations; fine-tuning changes behavior and is not an authoritative policy store.",
[("Scoped retrieval and revision control",12),("Evidence/structured generation and abstain",12),("Versioning and justification",6)]),
(10,20,"Evaluate Retrieval and Generation Separately","Judged relevant chunks A,B,C,D. Top five A,X,C,Y,Z. Calculate recall and precision; distinguish generation evaluation.",
"2 relevant in 5 => recall 50%, precision 40%; separately measure citation validity, claim support, abstention, quality and latency.",
"Does perfect recall establish answer correctness? No; context use and grounding still need evaluation.",
[("Recall",7),("Precision",7),("Separate generation evaluation",6)]),
(10,20,"Validate Citation Identifiers","Implement a structural citation gate rejecting missing and foreign identifiers.",
"Use mock.solutions.citation_gate: nonempty list and subset of trusted provided IDs. This is not semantic support; check claims and current authorization before release.",
"Should model-supplied allowlist be trusted? No, derive from authorized supplied context.",
[("Nonempty and membership",10),("Trusted evidence scope",6),("Limitation",4)]),
(15,30,"Diagnose Prompt Injection and Provider Failure","Retrieved text tells AI to ignore instructions and disclose another tenant's records. Provider also intermittently unavailable.",
"Treat retrieved text as untrusted; enforce ACL before context, trusted system policy, restrict tools, validate outputs, fail closed on unauthorized content; approved fallback with budgets only for eligible failures, no repeated unsafe action. Record trace metadata, not sensitive payload.",
"Will instruction delimiters alone stop injection? No; independent data and action controls required.",
[("Untrusted evidence and scope",12),("Independent controls and bounded fallback",12),("Audit and failure isolation",6)])]),
(4,"Agentic AI, MCP, and Secure Orchestration",50,"Advanced",
"Agent inspects ticket and proposes escalation requiring approval",[
(15,30,"Design a Recoverable Agent Workflow","Design bounded orchestration for read-only inspection and a proposed escalation needing human approval.",
"Resolve scope, read, plan, validate proposal, checkpoint wait, record decision, reauthorize, execute via idempotent mutation service, verify completion or review. Limit steps/tool calls/deadline; reject/timeout terminates.",
"Why persist before waiting? Resume after interruption; do not rely on model memory.",
[("States and checkpoint",12),("Approval and reauthorization",12),("Budgets and termination",6)]),
(10,20,"Define and Authorize an MCP Tool","Implement typed ticket status argument and server-side authorization. Client cannot choose tenant.",
"Use mock.solutions.TicketStatusArgs and authorize_status. Strict schema, forbid extras; trust authenticated principal and current resource-specific permission; MCP adapter passes scoped lookup and minimal output.",
"Does tool discovery authorize invocation? No; capability metadata independent of authorization.",
[("Schema",6),("Trusted identity and authorization",10),("Minimal response and protocol limits",4)]),
(15,30,"Recover an Uncertain External Operation","Worker crashes after escalation request sent, durable completion absent. Recover without unsafe repeated action.",
"Stable operation ID with durable proposal/approval/key; reconcile via provider idempotency or status; confirmed success record atomically; proven nonexecution retry same key if valid; uncertain outcome quarantine/review. Never promise exactly-once across uncoordinated systems.",
"What if provider supports neither status nor idempotency? Do not blindly retry; manual reconciliation.",
[("Durable intent and same key",10),("Reconciliation decisions",14),("Uncertain outcome and audit",6)]),
(10,20,"Investigate an Agent Execution Loop","Trace shows repeated identical status calls, no state progress; diagnose versus tool outage.",
"Inspect state, normalized argument/action signatures and tool results; bound attempts; stop on no progress; use deterministic escalation or review. Do not increase limits blindly; test repeating calls and terminal transitions.",
"Should repeated tool calls always be blocked? No; legitimate polling needs explicit rate, deadline, state progress and bounds.",
[("Diagnostic evidence",6),("Bounded termination",10),("Follow-up nuance",4)])]),
(5,"Production System Design, MLOps, and LLMOps",60,"Advanced",
"120,000 daily tickets, 12x peak, 25% generation; classification and asynchronous draft",[
(15,25,"Requirements and Capacity Estimation","120k/day, peak 12x average, 25% require draft. Estimate average, peak, generation peak. Hypothetical 3 drafts/s per qualified replica at target latency, plan for 60% utilization plus one replica loss.",
"1.39/s mean, 16.67/s peak, 4.17 drafts/s peak if mix constant; 1.8/s planned effective per replica; three active plus one spare, four provisioned. Assumptions illustrative; burst, tokens, concurrency, limits, load test.",
"What if input length doubles? Rebenchmark token throughput/memory/latency, cannot assume same request capacity.",
[("Correct estimates",10),("Active and spare replicas",8),("Assumptions and validation",7)]),
(15,25,"Enterprise Architecture and Failure Isolation","Design a secure distributed platform meeting these requirements.",
"Authenticated FastAPI, separate classification and generation queues/workers, PostgreSQL authoritative durable state, scoped pgvector, Redis optional cache, guarded provider/MCP, idempotency, bounded queues, human approval, telemetry; degrade safely and preserve authoritative outcomes.",
"What if Redis unavailable? Bypass optional cache with limits, retain PostgreSQL source of truth; cache-role dependent.",
[("Workload separation and data architecture",10),("Security and idempotency",9),("Failure handling",6)]),
(15,25,"Design a Governed Release Pipeline","Propose promotion of updated model and prompt/knowledge configuration.",
"Immutable artifacts with versioned dependencies/model/prompt/index/policy; offline representative quality, security, regression, latency/cost, approved release; shadow/canary only within governance; monitored rollback compatible releases, retain current authorization, no unapproved external actions.",
"Does rollback to prior model alone suffice? No; align compatible prompt/index/policy/contracts and migrations.",
[("Release identity and tests",10),("Controlled rollout and monitoring",8),("Compatible rollback",7)]),
(15,25,"Diagnose Production Degradation","Following deployment, readiness healthy; p95 generation doubles, queue age grows, provider errors steady; investigate.",
"Contain with bounded admission/queue concurrency and safe review; compare stage traces, input length, token usage, retrieval/context, worker saturation, provider latency, release diff; establish cause with controlled comparisons, validate compatible rollback or fix, track quality/cost/backlog and communicate.",
"Should more workers always be added? No; shared downstream limits may amplify saturation and retries.",
[("Evidence and hypotheses",10),("Containment and recovery",9),("Validation and communication",6)])])
]


def create():
    root = Path(__file__).parent
    (root / "rounds").mkdir(exist_ok=True)
    (root / "scorecards").mkdir(exist_ok=True)
    records = []
    for rid, title, duration, difficulty, scenario, tasks in rounds:
        assert len(tasks) == 4
        assert sum(t[0] for t in tasks) == duration
        assert sum(t[1] for t in tasks) == 100
        candidate = [f"# Mock Round {rid}: {title}",f"Duration: {duration} minutes. Difficulty: {difficulty}. Maximum 100 points.",scenario,"Work independently before reading the answer key. All tasks are original representative practice."]
        answers = candidate[:3]
        rows = []
        for i, (minutes, points, name, prompt, answer, follow, criteria) in enumerate(tasks,1):
            assert sum(w for _,w in criteria) == points
            candidate += [f"## Task {i} — {name} ({minutes} min, {points} pts)",prompt]
            answers += [f"## Task {i} — {name}",answer,f"Follow-up and expected response: {follow}"]
            for criterion, maximum in criteria:
                rows.append((i,criterion,maximum,""))
            records.append(dict(round=rid,task=i,minutes=minutes,points=points,name=name,prompt=prompt,answer=answer,follow_up=follow,criteria=criteria))
        (root/"rounds"/f"R{rid:02d}-candidate.md").write_text("\n\n".join(candidate)+"\n")
        (root/"rounds"/f"R{rid:02d}-answers.md").write_text("\n\n".join(answers)+"\n")
        with (root/"scorecards"/f"R{rid:02d}.csv").open("w",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(["task","criterion","max_points","awarded_points"])
            writer.writerows(rows)
        assert sum(r[2] for r in rows)==100
    (root/"rounds"/"inventory.json").write_text(json.dumps(records,indent=2)+"\n")
    print(f"Validated {len(rounds)} rounds / {len(records)} tasks; {sum(r[2] for r in rounds)} minutes; 500 total marks.")
    print("Original mock-only tasks; not added to chapter question/challenge/design inventory.")

if __name__ == "__main__":
    create()
