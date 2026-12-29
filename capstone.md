# EAEP deployment and acceptance paths

**Candidate only.** The local acceptance profile, native distributed queue, and enterprise integration profile are distinct. Do not expose the lab publicly or connect to real customer systems.

## Local acceptance

From the root in Python 3.12.16, install requirements-capstone.txt and requirements-test.txt in a clean environment. Run python scripts/run_cpu_tests.py. This includes true loopback Uvicorn HTTP and subprocess lease-recovery tests; it is separate from Docker acceptance. Generate an ASCII lab token, set EAEP_LAB_TOKEN in your shell and run:

    docker compose -f compose.capstone.yaml config
    docker compose -f compose.capstone.yaml up --build -d --wait

This profile uses the synthetic model, fixture encoder, deterministic provider and read-only ticket view. It does not establish native DB or external integration.

## Native queue

Run python scripts/create_local_env.py, then docker compose config and docker compose up -d --build. Verify readiness, submit a synthetic request with Authorization: Bearer <local token> and Idempotency-Key, and poll /predictions/{job_id}. Run two workers, verify lease recovery and cache fallback. Run python -m scripts.native_queue_recovery with EAEP_NATIVE_TEST=1 ONLY on this disposable stack to check Redis outage fallback, stopped worker recovery, persisted results and new successful work after a controlled PostgreSQL outage, duplicate and denied admission. Run 52497261727 verified this exact native recovery sequence on isolated GitHub runners. The local HTTP load benchmark is distinct from native recovery. For measured native load after readiness, use:

    EAEP_NATIVE_TEST=1 python -m scripts.native_queue_load --workers 1
    docker compose up -d --scale worker=2 --wait
    EAEP_NATIVE_TEST=1 python -m scripts.native_queue_load --workers 2

The first command assumes one worker is running. This is an isolated 60-job/8-client benchmark per configuration, with one authoritative result per submission, exact replay identity and score checks. The measured reports are generated under reports/; do not extrapolate to production.

## Enterprise integration candidate

Use a **new disposable** volume (never reuse an actual customer database). Set EAEP_PGVECTOR_IMAGE to the PostgreSQL 17 + pgvector 1.0.0 image digest verified in the isolated GitHub run: pgvector/pgvector@sha256:5b07d56d9dff59b4dcfa6bb385f1870c9c4a2f30389bab4444e8d361e0739061. Confirm platform compatibility before pulling. The migration explicitly checks extension version. The overlay publishes DB and Redis ports on loopback solely for the host acceptance process.

    docker compose -f compose.yaml -f compose.enterprise.yaml config
    docker compose -f compose.yaml -f compose.enterprise.yaml up -d --build

Build a compatible isolated host environment from the core, capstone, distributed, graph, embeddings, retrieval, provider and ops manifests; install CPU torch separately using requirements-dl.txt. Resolve transitive versions in that environment and run pip check. Do not install all optional GPU or judge profiles together. Download only the pinned MiniLM model via python -m eaep.retrieval.minilm --download; the reader chooses whether to permit model access.

Export EAEP_DATABASE_URL for the restricted eaep_runtime role, EAEP_REDIS_URL for loopback Redis, EAEP_LAB_TOKEN from the generated local .env, and EAEP_NATIVE_TEST=1. For checkpointing, provision a dedicated lab database/schema with a trusted role allowed to initialize checkpoint tables, then use a restricted trusted checkpoint connection. Set EAEP_CHECKPOINT_DSN to that DSN and initialize the saver with python -c 'import os; from eaep.agents.postgres_graph import setup; setup(os.environ["EAEP_CHECKPOINT_DSN"])'. Never expose this DSN to an untrusted model/caller. A deployer must review grants and tenant separation in the selected schema. The acceptance scenario uses a single trusted reviewer in a synthetic environment.

    python -m unittest tests.e2e.test_native -v
    python -m unittest tests.test_resume tests.test_mcp -v
    python -m eaep.ops.mlflow_train artifacts/mlflow
    python -m eaep.enterprise "sqlite:///$(pwd)/artifacts/mlflow/tracking.db"

Acceptance requires a native prediction, release-scoped MiniLM retrieval, typed MCP observation through the SDK, a durable checkpoint resume and one authoritative staged effect, exact registry reload/release rejection/rollback, and trace evidence. The command fails closed if a dependency or gate fails. GitHub run 52497953012 completed the disposable PostgreSQL 17/pgvector, MiniLM, MCP, native durable checkpoint, staged-effect, MLflow rollback and trace fixture acceptance. Run 52499511416 verified the forced HNSW plan test (Recall@3 1.0); its native queue load timed out after the earlier restart. The worker retry correction and strengthened post-outage admission test require a fresh runner. The test used a dedicated disposable checkpoint database; it does not certify production permissions, independent semantic quality or deployment. Optional Kubernetes, GPU, hosted providers, hosted judge and Langfuse are separate profiles and never required for the basic local study path.

Clean up disposable containers and volumes only when you no longer need the synthetic data. The separate optional Kubernetes manifests cover the local capstone, not a certified full enterprise deployment.
