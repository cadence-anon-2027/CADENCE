<div align="center">

# CADENCE: Cognitive-Action Deconfounded Evolution for Calibrated Computer-Use Agent Evaluation

[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-1d4ed8.svg)](pyproject.toml)
[![Typechecked: mypy --strict](https://img.shields.io/badge/mypy-strict%20100%25-2563eb.svg)](pyproject.toml)
[![Chrome MV3 Recorder](https://img.shields.io/badge/Chrome%20MV3-v1.0.0-d97706.svg)](extension/app/manifest.json)
[![Episodes Evaluated: 32,655](https://img.shields.io/badge/Benchmarks-32%2C655%20Episodes-7c3aed.svg)](benchmarks/results/fp_agent_7728.json)

**[Technical Report (`CADENCE_Technical_Report.pdf`)](CADENCE_Technical_Report.pdf) · [One-Command Verifier (`verify_artifact.py`)](verify_artifact.py) · [Documentation](docs/index.md) · [Interactive Demo](demo/index.html)**

**Anonymous Repository:** https://github.com/cadence-anon-2027/CADENCE

</div>

---

**CADENCE** (**C**ognitive-**A**ction **D**econfounded **E**volution **N**etwork for **C**alibrated **E**valuation) is an end-to-end stochastic, hypergraph-structural, and second-order contrast-deconfounded framework for **privacy-preserving behavioral evaluation of autonomous Computer-Use Agents (CUAs)**, **multi-LLM backbone attribution**, **split-conformal open-set abstention**, and **sub-episode human↔agent takeover localization**.

Operating strictly on structural spatial-temporal telemetry (**zero raw text, zero URLs, zero screenshots**), CADENCE segments cascade-clean DOM/OS streams into **12 cognitive-motor Elementary Interaction Units (EIUs)** embedded in an 8-dimensional neuromotor phase space ($s_k \in \mathbb{R}^8$) and couples continuous irregular-time stochastic bridges with hierarchical cognitive-action discourse hypergraphs to defeat coordinated stealth mimicry (`GhostCursor` cubic B-splines, `DarkAgent`/`Behavium` joint motor-tempo wrappers) while generalizing zero-shot across unseen agent families, tasks, and websites.

<p align="center">
  <img src="assets/cadence_framework.png" alt="CADENCE System Architecture" width="98%">
</p>

---

## One-Command Reproducibility Quickstart (`< 20s` on CPU)

Verify all mathematical theorems, zero-PII privacy schemas, timing-invariance properties, end-to-end training/calibration/takeover pipelines, all 32,655 benchmark episode ledgers, unit/property tests, and SHA-256 artifact integrity on pure CPU (zero GPU, zero network access, zero private data required):

```bash
python -m pip install -r requirements.txt
python verify_artifact.py
```

`verify_artifact.py` executes five deterministic verification gates and exits `0` after printing `ALL_CHECKS_PASSED`:

1. **Zero-PII Schema & Privacy Gate** — Validates all bundled traces (`examples/traces/*.json`) against Draft 2020-12 JSON Schemas (`cadence-trace-v2`, `cui-trace-v2`, `cui-trace-v1`) and `assert_privacy_clean()`.
2. **Theorem 1 Exactness & Tridiagonal Speedup Gate** — Verifies exact $\mathcal{O}(Td^2)$ tridiagonal irregular-time anisotropic Brownian bridge log-density evaluation (`IrregularBrownianBridge`) against dense $\mathcal{O}(T^3 + T^2 d)$ matrix inversion (`dense_bridge_log_density_reference`) across $T \in \{64, 256, 512\}, d=8$ ($|\Delta| < 10^{-12}$) and positive definiteness of trace-preserving shrinkage $\hat{\Sigma}_{\gamma_s} \succ 0$.
3. **RC-IMH Monotonic Clock-Shift Invariance Gate** — Applies nonlinear order-preserving monotonic timestamp warpings and verifies exact invariance ($\|x_{\text{motif}}(\tau) - x_{\text{motif}}(\tilde{\tau})\|_\infty < 10^{-15}$).
4. **Theorem 2 OCTD Contraction, Proposition 1 Conformal Gate & Viterbi Takeover Gate** — Verifies task-dominant scatter contraction with $<10^{-12}$ perturbation on $\operatorname{span}(U_r)^\perp$, empirical RBF-HSIC reduction, split-conformal human coverage, and sub-episode takeover localization on `examples/traces/coexec_handoff.json`.
5. **32,655-Episode Evidence Ledger, `py_compile`, Pytest & Integrity Gate** — Verifies all four benchmark JSON ledgers (`624 + 7,728 + 23,103 + 1,200 = 32,655` episodes), cross-checks frozen hyperparameters (`configs/default_hyperparameters.json`), compiles all `.py` modules, runs the full `pytest` suite (`tests/`), checks `CADENCE_Technical_Report.pdf`, and verifies `SHA256SUMS.txt`.

---

## Theoretical Pillars & Core Modules

| Pillar | Module | Core Formulation | Empirical Impact |
| :--- | :--- | :--- | :--- |
| **1. Stochastic Bridge Kinematics** | [`PC-MBB`](src/cadence/bridge/wiener.py) | Exact $\mathcal{O}(Td^2)$ ($\mathcal{O}(T)$ linear in $T$ for fixed $d=8$) irregular-time anisotropic pinned Wiener precision factorization & shrinkage covariance MLE (**Theorem 1**, $d_b=38$) | **$323.99\times$ speedup** at $T=1024$ (`0.55 ms` vs. `177.48 ms`, $\|\Delta\| < 10^{-14}$); exposes micro-vs.-episode multiscale spline mimicry gaps |
| **2. Hierarchical Action Discourse** | [`RC-IMH`](src/cadence/motif/hypergraph.py) | Three-level Recursive Interaction Hypergraph (`12 Leaf EIUs -> 4 Sub-Goal Clause Types -> Page-Epoch Uber-Edges`) lifted to a directed Levi graph (`18 motifs`, `MF-ITF`, `WHD`, $H_{\text{role}}$, $d_m=44$) | **Clock-invariant** (+17.00 Macro-F1 under `Jitter-500ms`); uncovers a **34.94% mean motif diversity collapse** where all 7 verification motifs (**33.74%** human mass) drop to **0.00%** across 14 frontier LLMs |
| **3. Contrast Environment Deconfounding** | [`OCTD`](src/cadence/deconfound/hsic.py) | Symmetric contrast contraction $P_{\text{orth}}$ on $C_\gamma = S_{E\mid A} - \gamma S_{A\mid E}$ (**Theorem 2**) paired with **dual-geometry fusion** (subspace-contracted GRL-SupCon network + coordinate-masked trees) | Cuts kernel RBF-HSIC task confounding by **92.13%** (`0.0176 -> 0.0014`) and cross-task calibration error by **71.43%** |
| **4. Conformal & Takeover Auditing** | [`STTC-CPA`](src/cadence/calibration/takeover.py) | Selective test-time anchor calibration, **Gödel $t$-norm split-conformal human manifold gate** (**Proposition 1**), Mahalanobis-Helmholtz novelty, and $\mathcal{O}(M)$ Viterbi takeover decoding | **96.45% BA** against `DarkAgent` mimicry, **97.93%** unseen-family open-set AUROC, and **85.31% Temporal IoU** on sub-episode handoffs |

---

## Benchmark Suite & Verified Results (32,655 Real Episodes)

All quantitative claims in [`CADENCE_Technical_Report.pdf`](CADENCE_Technical_Report.pdf) are backed by deterministic JSON ledgers in [`benchmarks/results/`](benchmarks/results/fp_agent_7728.json) and verified via `python tools/ci/verify_evidence.py`:

### 1. Adversarial Stealth Evasion & Zero-Shot CUA Detection ([`cadence_arena_2027.json`](benchmarks/results/cadence_arena_2027.json), [`fp_agent_7728.json`](benchmarks/results/fp_agent_7728.json))

| Method | Arena-2027 `GhostCursor` (BA % ↑) | Arena-2027 `DarkAgent` (BA % ↑) | FP-Agent 3-Fold `LOTO` (ECE % ↓) | 21-Cell `LOAFO × LOTO` (BA % ↑) | 21-Cell `LOAFO × LOTO` (AUROC % ↑) | 21-Cell `LOAFO × LOTO` (ECE % ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Legacy-CUA23 | 82.35 | 50.00 | 16.83 | 81.65 | 86.35 | 27.15 |
| BeCAPTCHA-Seq | 59.60 | 49.31 | 4.79 | 93.50 | 99.39 | 8.02 |
| AgentLSTM | 89.71 | 55.88 | 8.65 | 80.84 | 82.69 | 14.00 |
| KnownActions-XGB | 72.06 | 50.00 | 6.00 | 94.25 | 99.43 | 7.39 |
| AgentShield-Kin | 82.35 | 50.00 | 8.68 | 98.98 | 99.91 | 12.11 |
| FP-Agent | 72.06 | 50.00 | 1.01 | 98.76 | 99.99 | 1.54 |
| BBScoreV2-Traj | 50.00 | 50.00 | 0.99 | 99.02 | 99.93 | 1.08 |
| ToS-HyperGAT | 66.18 | 61.76 | 2.02 | 97.65 | 99.24 | 2.06 |
| **CADENCE (Ours)** | **97.92** | **96.45** | **0.78** | **99.03** | **100.00** | **0.63** |

### 2. 14-LLM Backbone Attribution & Collaborative Takeover Localization ([`known_actions_14llm.json`](benchmarks/results/known_actions_14llm.json), [`coexec_and_ablations.json`](benchmarks/results/coexec_and_ablations.json))

| 14-LLM Attribution ($N=23,103$) | `2Wiki` ECE (%) ↓ | `WebShop` F1 (%) ↑ | `WebShop` ECE (%) ↓ | `2Wiki -> FRAMES` F1 (%) ↑ | `WebShop -> DeepShop` F1 (%) ↑ | `Wiki -> Amazon` F1 (%) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Legacy-CUA23 | 7.04 | 56.95 | 7.63 | 35.05 | 41.60 | 22.13 |
| BeCAPTCHA-Seq | 3.86 | 19.10 | 3.82 | 14.45 | 14.50 | 10.62 |
| AgentLSTM | 7.27 | 53.34 | 14.40 | 29.57 | 36.77 | 20.46 |
| BBScoreV2-Traj | 4.11 | 47.99 | 3.80 | 32.03 | 25.57 | 10.43 |
| ToS-HyperGAT | 8.34 | 51.83 | 6.23 | 33.01 | 35.92 | 12.26 |
| AgentShield-Kin | 17.34 | 69.04 | 15.23 | 39.41 | 51.33 | 26.60 |
| KnownActions-XGB | 3.28 | 78.97 | 3.35 | 41.25 | 56.09 | 29.17 |
| FP-Agent | 3.63 | 79.85 | 4.31 | 42.70 | 57.63 | 29.27 |
| **CADENCE (Ours)** | **3.10** | **80.47** | **2.61** | **53.95** | **57.81** | **30.58** |

| Collaborative Takeover Auditor (`CADENCE-CoExec`, $N=1,200$) | Temporal IoU (%) ↑ | Frame Accuracy (%) ↑ | Switch F1@5 (%) ↑ |
| :--- | :---: | :---: | :---: |
| Sliding-FPAgent | 24.93 | 49.87 | 0.00 |
| Heuristic-CP | 30.03 | 51.85 | 10.24 |
| Sliding-CUA23 | 59.65 | 74.26 | 39.47 |
| Sliding-KnownActions | 60.52 | 75.41 | 40.80 |
| **CADENCE-CPA (Ours)** | **85.31** | **91.55** | **78.91** |

---

## CLI, Interactive Workbench (`CADENCE Studio`) & Full Dataset Reproduction

### 1. Editable Install & CLI Commands

```bash
python -m pip install -e .
cadence doctor
cadence validate examples/traces/human_session.json
cadence extract examples/traces/human_session.json -o human_features.json
cadence takeover examples/traces/coexec_handoff.json
```

### 2. Launch `CADENCE Studio`

```bash
cadence studio --host 127.0.0.1 --port 8765
```

Or open the standalone zero-dependency workbench directly in any browser via [`demo/index.html`](demo/index.html).

<p align="center">
  <img src="assets/cadence_studio_demo.png" alt="CADENCE Studio Interactive Workbench" width="96%">
</p>

### 3. Re-Running Full External Benchmarks (`CADENCE_DATA_DIR`)

To re-execute the full 32,655-episode benchmark runners from raw external corpora (outside git to preserve zero-PII boundaries), download the public **FP-Agent** (`arXiv:2605.01247`, `fp_agent/raw_dataset.json`) and **Known By Their Actions** (`CoffeeGitta/known-actions-traces`, `known_actions/*.parquet`) datasets into `$CADENCE_DATA_DIR` (defaults to `./data_private`):

```bash
python -m pip install -e ".[benchmarks]"
export CADENCE_DATA_DIR=/path/to/data_private
python benchmarks/run_fp_agent_benchmark.py
python benchmarks/run_known_actions_benchmark.py
python benchmarks/run_coexec_and_ablations.py
```

### 4. Chrome Manifest V3 `CADENCE Trace Recorder`

`extension/` contains the Manifest V3 browser telemetry recorder with strict client-side keystroke coarsening and zero raw text/URL capture:

```bash
npm --prefix extension ci
npm --prefix extension run lint
npm --prefix extension test
npm --prefix extension run package
```

---

## Repository Structure

```text
CADENCE-Anonymous-Artifact/
├── CADENCE_Technical_Report.pdf        # Self-contained anonymous technical report, proofs & extended tables
├── verify_artifact.py                  # Deterministic <20s pure-CPU theoretical & empirical verifier
├── configs/
│   └── default_hyperparameters.json    # Frozen cross-benchmark hyperparameter & vocabulary manifest
├── assets/                             # System architecture & CADENCE Studio figures
├── benchmarks/                         # Full-scale benchmark runners & verified JSON ledgers (32,655 episodes)
│   ├── assets/                         # Local Arena web-application task screenshots
│   ├── live_arena/                     # Self-contained local multi-domain web apps & stealth arena runner
│   └── results/                        # cadence_arena_2027, fp_agent_7728, known_actions_14llm, coexec_and_ablations
├── demo/                               # Standalone zero-dependency CADENCE Studio web workbench
├── docs/                               # Architecture, CLI, Studio, Chrome MV3 recorder, and verification docs
├── examples/traces/                    # Canonical zero-PII sample traces (human_session, coexec_handoff, minimal)
├── extension/                          # Chrome Manifest V3 CADENCE Trace Recorder (v1.0.0) + unit/E2E suite
├── src/cadence/                        # Core Python package (strict mypy)
│   ├── schemas/                        # JSON Schema (Draft 2020-12) contracts for zero-PII telemetry
│   ├── trace/                          # Multi-source trace ingestion, privacy guard & 12-EIU cascade deduplicator
│   ├── bridge/                         # PC-MBB: exact O(Td^2) tridiagonal irregular Wiener bridge & 38d encoder
│   ├── motif/                          # RC-IMH: 3-level recursive hypergraph, Levi lift & 44d motif extractor
│   ├── deconfound/                     # OCTD: contrast scatter contraction, RBF-HSIC & dual-tower GRL-SupCon net
│   ├── calibration/                    # STTC-CPA: selective test-time calibration, Gödel gate & Viterbi takeover
│   ├── baselines/                      # 8 external & classical baselines under unified fit/predict_proba API
│   ├── evaluation/                     # BA, Macro-F1, AUROC, ECE, AUROC-OS, OSCR, IoU & bootstrap CI metrics
│   └── studio/                         # Loopback FastAPI workbench server & UI
├── tests/                              # Unit and Hypothesis property-based test suites
├── tools/                              # Deterministic extension packager & CI/evidence/secret/version gates
├── requirements.txt                    # Reproducible Python runtime & test dependencies
└── SHA256SUMS.txt                      # Cryptographic SHA-256 manifest of all repository files
```

---

## License & Privacy

Released under the [MIT License](LICENSE). All telemetry schemas and browser capture pipelines enforce strict client-side structural anonymization with zero PII, keystroke content, or pixel retention.
