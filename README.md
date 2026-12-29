# AI Engineering Interview Mastery — EAEP companion
Master Python Coding, Machine Learning, LLMs, RAG, AI Agents, MCP, System Design, MLOps, and LLMOps with Practical Questions, Challenges, and Mock Interviews

**Xto Vadking — First Edition, educational pre-release 0.2.6. Not production approved.** The clean 0.2.5 source passed all nine hosted workflow jobs; both optimization candidates and the local semantic judge failed qualification. The exact edition revision is independently checked before release; see the attached edition verification summary for its observed results.

The Enterprise AI Engineering Platform is a fictional multi-tenant support-ticket teaching project. This ZIP includes 260 question records, 35 coding challenges, 12 design cases and rubrics, five complete mock rounds, original synthetic data, source, tests and deployment instructions. Original synthetic candidate artifacts are preserved; fresh execution evidence is in VERIFICATION.md. Chapters 6.3–9 were reconstructed where the later source checkpoint was unavailable; reconstructed training and evaluation fixtures are explicitly separate from historical outcomes. See VERIFICATION.md and CHAPTER_RESOURCES.csv.

## Get the Book

[Kindle](https://www.amazon.com/dp/B0HWDXCFSX) · [Paperback](https://www.amazon.com/dp/B0HY8VVJDN) · [Hardcover](https://www.amazon.com/dp/B0HY99BQKB)

This development branch includes an additional [stabilization candidate](STABILIZATION.md). It does not replace the published first-edition archive.

## Installation and usage

From the extracted root, use Python 3.12.16. Linux/macOS:

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r environment/requirements-capstone.txt -r environment/requirements-test.txt
    python scripts/verify_environment.py
    python -m pip check
    python scripts/verify_companion.py
    python scripts/run_cpu_tests.py

Windows PowerShell uses .\.venv\Scripts\Activate.ps1. The basic CPU profile needs no paid API keys or GPU. Wheels depend on platform. The CPU profile was freshly installed on Linux x86_64; Windows/macOS require the same checks. Direct pinned profiles and the observed CPU closure are not a universal lock. Resolve each isolated profile on its supported platform, run pip check and save python -m pip freeze > profile-resolved.txt; record Python/platform and image digest. Review model and dependency licenses.

| Chapter / profile | Setup and example entry point |
|---|---|
| 1–2 | requirements-core.txt, requirements-ml.txt; python -m eaep.generate_data; python -m eaep.ml.train |
| 3 | requirements-dl.txt (CPU torch separately); python -m eaep.deep.train |
| 4 | requirements-providers.txt for optional live adapters; python -m eaep.generation.demo for fixture |
| 5 | requirements-retrieval.txt; requirements-embeddings.txt for MiniLM; requirements-pgvector.txt for native DB |
| 6 | requirements-agents.txt and requirements-graph.txt; python -m eaep.agents.graph_demo; python -m eaep.mcp.client; python -m eaep.agents.orchestration_demo |
| 7 | CPU torch + requirements-optimization.txt; python -m eaep.optimization.lora --download; python -m eaep.optimization.benchmark --variant fp32 (repeat int8); python -m eaep.optimization.release; python -m eaep.optimization.release_demo |
| 8 | requirements-distributed.txt; python -m eaep.distributed.demo; python -m eaep.distributed.load; python -m eaep.distributed.recovery; capstone.md for Compose |
| 8 multimodal | requirements-multimodal.txt + CPU torch; python -m eaep.cases.multimodal --download |
| 9 | separate requirements-ragas.txt and requirements-deepeval.txt; requirements-ops.txt; optional requirements-langfuse.txt; python -m eaep.ops.release; python -m eaep.ops.diagnostics; python -m eaep.ops.mlflow_train artifacts/mlflow |
| 10 | capstone.md; python -m eaep.ops.interview_incident; tests/test_capstone.py; eaep.enterprise for native integration |
| A–C | interview/questions.jsonl, challenges/inventory.jsonl, design/inventory.jsonl, mock/README.md, mock/assessment-guide.md, interview/competency-map.csv |

CHAPTER_RESOURCES.csv maps all 70 sections. Question IDs Qxx-yy map to book number and difficulty; all 78 advanced questions now contain an explicit follow-up and worked answer. The supplemental follow-ups do not change the 260 original numbered questions. Challenges and design cases have stable IDs. Mock candidate and answer/score materials are separate.

## Isolated execution profiles

Create a new virtual environment for each optional profile. Activate it before running commands from the extracted repository root. Install requirements-core.txt first unless the profile includes it. Model generation exercises that use downloaded pretrained weights require network access, sufficient disk/RAM and model license review. They are not included in the CPU fixture path. Example (Linux/macOS):

    python -m venv .venv-graph
    source .venv-graph/bin/activate
    python -m pip install -r environment/requirements-core.txt -r environment/requirements-graph.txt -r environment/requirements-providers.txt -r environment/requirements-test.txt
    python -m pip check
    NO_PROXY="*" no_proxy="*" python -m unittest tests.test_resume tests.test_mcp tests.test_tools tests.test_providers -v

The command uses local-only fixture model calls, SDK mock transports and loopback MCP. The proxy override is for these offline/loopback tests only (do not use it for package downloads or live provider calls). For PowerShell use `$env:NO_PROXY = "*"`; restore your usual proxy settings before network operations. No hosted credentials are required. Run graph_demo, MCP client and orchestration_demo with the same loopback-only environment.

For Chapter 3 and the optional embedding and adaptation profiles, use a separate activated venv:
    
    python -m pip install -r environment/requirements-core.txt -r environment/requirements-test.txt
    python -m pip install -r environment/requirements-dl.txt
    python -m unittest tests.challenges.test_attention tests.challenges.test_neural_basics tests.challenges.test_pretraining tests.test_deep_candidate -v
    python -m eaep.deep.train

Work in a disposable copy of the extracted repository when regenerating data, trained artifacts or reports. Preserve the supplied original evidence and checksums. For pretrained RAG add:
    
    python -m pip install -r environment/requirements-retrieval.txt -r environment/requirements-embeddings.txt
    python -m eaep.retrieval.minilm --download
    EAEP_TEST_PRETRAINED=1 python -m unittest tests.test_pretrained_embeddings -v
    python -m eaep.retrieval.evaluate
    python -m eaep.rag.evaluate

The explicit EAEP_TEST_PRETRAINED switch enables execution after the pinned download succeeds (PowerShell: set $env:EAEP_TEST_PRETRAINED = "1" before the command). A skipped pretrained test means the model or profile is unavailable, not a pass. The optional adaptation profile is core + CPU torch + requirements-optimization.txt; run the chapter's LoRA download/training, benchmark and gate commands only after the model is accessible. Do not invent results when download fails.

For the isolated operations venv install:

    python -m pip install -r environment/requirements-capstone.txt -r environment/requirements-test.txt -r environment/requirements-ops.txt
    EAEP_REGISTRY_TEST=1 python -m unittest tests.test_release tests.test_ops -v

On Windows PowerShell set `$env:EAEP_REGISTRY_TEST = "1"`. Use a disposable project copy for the MLflow registry test because it records generated manifests and local artifacts. The local telemetry lab uses an explicitly always-on in-memory sampler for deterministic tracing; that is not a production collection recommendation. Separate RAGAS and DeepEval judge profiles require core plus their own manifests; ID metrics and case construction do not require provider keys; live semantic judges are separate, credentialed exercises.

## Artifact reconstruction

- Original local trained candidates and synthetic data are supplied with hashes. Use only trusted author artifacts; never deserialize unknown joblib or PyTorch files.
- Run the pinned LoRA training commands for the new 40-row synthetic fixture. The adapter and reports/adaptation.json are generated on execution; the lost historical weights are not fabricated. The CPU baseline and merged adapter normalize parameters to FP32 before dynamic INT8 quantization; this avoids unsupported BF16 activation input. Run FP32 and INT8 benchmarks; batch-one p50/p95, aggregate throughput, quality, cache agreement, serialized state bytes and platform-specific peak process RSS (not GPU memory) are recorded. reports/benchmark_manifest.json is generated when both reports exist. Export optional merged weights via python -m eaep.optimization.export_for_vllm; see serve_vllm.md.
- Golden evaluation data are newly reconstructed. The curated judge replay exercises disagreement logic, not actual LLM inference. The local judge uses real pretrained weights and a separately labeled 12-case calibration: from the CPU optimization environment run python -m eaep.evaluation.local_judge --download --calibrate. The lab qualification rule is accuracy >=0.8 and zero false acceptances; results never authorize production. Optional hosted judge requires separately approved provider access.
- After registering a model, run python -m eaep.ops.governed_release "sqlite:///$(pwd)/artifacts/mlflow/tracking.db" for actual registry/release evidence. The historical metrics are not fresh executions.
- Native deployment, checkpoint and effect orchestration are in capstone.md. Clean-repository source run 52552845395 passed all nine jobs: native PostgreSQL/Redis recovery, MiniLM, native pgvector/RLS, joined enterprise fixture, actual adapter/INT8 benchmarks and the independent local semantic judge calibration. The judge failed qualification and the adapted candidates were rejected. Earlier run IDs in VERIFICATION.md are historical staging records, not public run links. Local actual MCP v2 and MLflow SQLite tests are recorded separately. Optional Kubernetes is for the synthetic capstone.

## Focused verification

    python -m unittest tests.test_restored_core tests.test_evaluation_security tests.test_agent_integration -v
    python scripts/verify_companion.py

Run optional and native tests in their declared environments. Native tests require EAEP_NATIVE_TEST=1 plus the disposable lab. VERIFICATION.md separates historical and fresh evidence. Checksums detect changes, not authenticity.

## Security and use

Generate .env with python scripts/create_local_env.py; it refuses to overwrite existing credentials. .env.example contains inert values. Never commit secrets, private employer/customer data, caches or the manuscript. Keep endpoints local and use synthetic inputs. See USAGE.md and THIRD_PARTY_NOTICES.md. Paid APIs, hosted observability, GPU, cloud and cluster services are optional and may incur charges.

## Edition and release download

Repository: https://github.com/xtovadking/ai-engineering-interview-mastery

First Edition release: https://github.com/xtovadking/ai-engineering-interview-mastery/releases/tag/v0.2.6-first-edition

Download the attached `ai-engineering-interview-mastery-eaep-v0.2.6-first-edition.zip` and its release verification summary; the summary identifies the exact ZIP SHA-256 and source revision. Check the digest before extraction (Linux: `sha256sum ai-engineering-interview-mastery-eaep-v0.2.6-first-edition.zip`; macOS: `shasum -a 256 ai-engineering-interview-mastery-eaep-v0.2.6-first-edition.zip`; PowerShell: `Get-FileHash ai-engineering-interview-mastery-eaep-v0.2.6-first-edition.zip -Algorithm SHA256`). Do not use GitHub's automatically generated source archive as a substitute. The internal SHA256SUMS.txt covers the payload after extraction. This is the approved individual-study resource, not a production-ready system or an open-source licensing grant. The edition-specific pre-release tag remains fixed; later corrections should use new release tags.

Report reproducible issues through GitHub Issues using the repository Issues tab: include section/challenge ID, Python/platform, sanitized command and traceback, and expected versus observed behavior. Never include API tokens, actual customer data, full manuscript pages or confidential employer materials. See USAGE.md for approved educational-use terms and THIRD_PARTY_NOTICES.md for independent third-party terms.
