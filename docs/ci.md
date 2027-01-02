# Reproducibility & Verification Gates

CADENCE ships with automated, pure-CPU verification gates requiring zero external network calls or private user data:

1. **End-to-End Artifact Verifier (`verify_artifact.py`)**:
   - `python verify_artifact.py` — executes all five theoretical, privacy, invariance, pipeline, evidence-ledger, compilation, `pytest`, PDF-hygiene, and `SHA256SUMS.txt` integrity checks in under 20 seconds on CPU.
2. **Version & Secret Hygiene (`tools/ci/`)**:
   - `python tools/ci/check_versions.py` — verifies version parity (`1.0.0`) across `pyproject.toml`, `src/cadence/__init__.py`, `extension/app/manifest.json`, `extension/package.json`, and `extension/package-lock.json`.
   - `python tools/ci/scan_secrets.py` — scans text files for API credentials, tokens, private keys, and disallowed endpoints without echoing matched secrets.
   - `npm --prefix extension run lint` — ESLint v10 static analysis over the Chrome Manifest V3 extension.
3. **Strict Type Checking**:
   - `mypy` (`--strict` configured in `pyproject.toml`) over `src/cadence`.
4. **Python Unit & Hypothesis Property Suite (`tests/`)**:
   - `pytest -q -p no:cacheprovider` covering zero-PII schema/privacy validation, Theorem 1 ($\mathcal{O}(Td^2)$ vs. $\mathcal{O}(T^3 + T^2 d)$ exactness), RC-IMH timing invariance, Theorem 2 OCTD HSIC reduction, Proposition 1 conformal gating, Viterbi takeover decoding, all 8 baselines, CLI subcommands, and the FastAPI `CADENCE Studio` server.
5. **Chrome Extension Unit & Coverage Suite (`extension/`)**:
   - `npm --prefix extension test` and `npm --prefix extension run test:coverage`.
6. **Benchmark Evidence Integrity (`tools/ci/verify_evidence.py`)**:
   - `python tools/ci/verify_evidence.py` — validates all four real-evaluation JSON artifacts (`32,655` total episodes) under `benchmarks/results/`.
