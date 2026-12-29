# EAEP mock interviews — Appendix B
Five original representative practice rounds, not actual employer questions. Read the corresponding candidate sheet before its answer key. Candidate sheets omit worked answers. The task-specific scorecards award partial credit up to 100 per round, with the generic six-competency 100-point rubric retained for cross-round comparison. No double counting; the 20 mock tasks are separate from the 260-question, 35-challenge and 12-design-case editorial targets. No score guarantees a hiring outcome. Beta-reader reliability checks are pending.

Use Python 3.12, NumPy 2.3.5 and Pydantic 2.13.4 for local mock solution checks. SQL uses named bound parameters in the in-memory SQLite fixture, not a PostgreSQL production run. No cloud credentials, model API calls, GPU, or live MCP server are required. The code verifies pure algorithmic, validation, and scope behaviors only; architecture/model answers are reasoned scenario solutions rather than demonstrated deployments.

Run: python -m unittest tests.test_mock_solutions tests.test_rubric -v
The answer keys refer to the corresponding executable implementations in mock/solutions.py.
