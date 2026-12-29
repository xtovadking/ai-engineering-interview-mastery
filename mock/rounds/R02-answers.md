# Mock Round 2: Deep Learning and Transformer Foundations

Duration: 50 minutes. Difficulty: Intermediate to advanced. Maximum 100 points.

Neural classifiers and transformer architectures for enterprise support

## Task 1 — Neural Network Training Diagnosis

Likely overfit; early stop, regularize, adjust capacity, diversity and distribution; restore best validated checkpoint.

Follow-up and expected response: Both losses high? Underfit, learning rate, labels, preprocessing, implementation.

## Task 2 — Numerically Stable Masked Softmax

Use mock.solutions.masked_softmax, mask before exponentiation, subtract permitted max, safe divide, all-masked zero; [[.5,.5,0],[0,0,0]].

Follow-up and expected response: Why mask? Padding and future tokens.

## Task 3 — Comparing Transformer Architectures

Encoder; encoder-decoder or decoder-only; decoder-only respectively. Evaluate quality, latency, memory, constraints.

Follow-up and expected response: Can decoder-only classify? Yes, via prompts, constrained outputs or adapted classification.

## Task 4 — Comparing Neural Model Deployment Candidates

Baseline reasonable initial choice; transformer when additional accuracy measurable; validated routing. Illustrative not measured.

Follow-up and expected response: What further evidence? Representative load, category quality, calibration, failures, concurrency, cost.
