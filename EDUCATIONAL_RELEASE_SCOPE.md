# v1.0.0 educational release scope

**AI Engineering Interview Mastery — Xto Vadking, First Edition.** The author explicitly approved a stable **educational** maintenance release with disclosed model-quality and optional dependency limitations following the stabilization audit. The original `v0.2.6-first-edition` tag, archive and manuscript resource instructions remain valid and immutable. This is neither a production platform release nor a grant of general open-source redistribution rights.

## Required educational controls

- Exact clean source, checksum-verified companion archive, fresh Python 3.12.16 CPU installation, complete regression, all 70 resource mappings, 260 original practice questions, 35 challenges, 12 cases and five mock interviews.
- Full existing applicable hosted regression (agent/MCP, ML/deep learning, local operations, actual native PostgreSQL/Redis/pgvector and recovery, actual CPU model and retrieval exercises); isolated Kubernetes capstone recovery; actual supplemental consensus NLI inference on the fixed 48 synthetic examples, zero false accepts and >=0.80 accuracy on every split.
- Real LoRA training and both recorded optimization benchmarks; unchanged positive quality thresholds. The expected educational outcome for the frozen teaching fixture is **failed model qualification and no model activated**. Confirm manual-review fallback with a scorer spy. The separate strict positive gate in `.github/workflows/stabilization.yml` remains intact and its observed failure is retained. Neither a green educational check nor this release is evidence of positive model qualification.
- No use of paid services, external credentials or customer data during release checks. Verify the exact public release asset and SHA-256 separate from GitHub's source archive.

## Explicit limitations and safety

- Model quality failed on a fresh synthetic holdout: FP32 review recall 16.7%, selective INT8 66.7%, versus 75% required. A larger independently reviewed, blinded dataset and predeclared evaluation are required for a positive quality claim. The original causal-LM judge failed; consensus NLI passed only the fixed synthetic sets. No independent human evaluation, production-model deployment or security guarantee.
- The optional multimodal profile pins Pillow 13.0.0 with unpatched GHSA-rr9w-vmjp-9cg9 (reviewed 29 December 2026). Generated RGB PNGs only; no untrusted input, ImageMath or hosted public service. Recheck and upgrade when a patched release is available. The core CPU advisory scan found no known issues in 27 pinned runtime packages, but the optional broader scan flagged the Pillow issue, skipped PyTorch +cpu, and did not cover all optional transitive closures. Independent security and legal/rights audit remains pending.
- Live OpenAI/Anthropic calls, hosted Langfuse, CUDA QLoRA and vLLM GPU serving remain optional and not live-verified. Native integrations are isolated synthetic lab evidence, not a production SLA. No independent third-party licensing clearance; no downloaded model weights are bundled.
- Original book resource paths are maintained, and additions are supplemental. Keep the prior edition release fixed; report reproducible issues in GitHub Issues with section, platform, sanitized commands/results and no private data.
