# Mock Round 1: Python, SQL, and Machine Learning

Duration: 45 minutes. Difficulty: Foundational to intermediate. Maximum 100 points.

Enterprise incident stream, urgency scoring, workload prioritization

## Task 1 — Python Streaming Algorithm

Use mock.solutions.rolling_alerts; (t-window,t] convention, evict expired events from a global deque and maintain tenant Counter. Average O(n), memory active events plus alerts; example [(20,'A'),(82,'A')].

Follow-up and expected response: Out-of-order arrivals? Bounded event-time buffering, late-event policy and watermarks.

## Task 2 — SQL Analytical Query

Use mock.solutions.SQL. Filter authorization/version/threshold before ROW_NUMBER; probability descending, ticket_id tie-break; select rn <= 2. Bind parameters at database interface.

Follow-up and expected response: Why ticket_id ordering? Deterministic ties.

## Task 3 — Detecting Machine Learning Data Leakage

Remove future information; rebuild point-in-time features; chronological or appropriately grouped splits; fit transformations on train only; independent holdout.

Follow-up and expected response: Does random splitting guarantee no leakage? No; related, repeated, time-dependent data may leak.

## Task 4 — Threshold Selection and Business Requirements

A satisfies mandatory recall; quantify false positives/review costs; select using validation data, freeze before test.

Follow-up and expected response: Where select threshold? Validation or OOF predictions, then independent test.
