# CADENCE Architecture & Mathematical Formulation

**CADENCE** (*Cognitive-Action Deconfounded Evolution for Calibrated Computer-Use Agent Evaluation*) models every browser or desktop episode as a coupled continuous-discrete stochastic process over an irregular wall-clock timeline, resolving four structural vulnerabilities of static aggregate computer-use agent (`CUA`) detectors:

1. **Per-action trajectory mimicry (`GhostCursor` / `DarkAgent` / `Behavium`)**: Synthetic B-spline cursor generators imitate local stroke smoothness within isolated clicks while resetting kinematic phase across LLM perception-planning-action (`PPA`) stalls.
2. **Timing-jitter vulnerability**: Injecting random sleeps or network latency shifts raw inter-event-interval histograms without altering the underlying cascade-clean cognitive-action discourse topology.
3. **Task & environment confounding**: Multi-domain benchmarks induce conditional dependence between behavioral features and task/interface geometry within each actor, causing un-deconfounded classifiers to memorize domain shortcuts.
4. **Open-set & hybrid co-execution blindness**: Closed-set episode classifiers neither guarantee finite-sample human coverage on unseen agent families nor localize sub-episode `Human <-> Agent` control handoffs.

## Four Core Modules

### 1. Phase-Coupled Multi-Scale Brownian Bridge (`PC-MBB`, `src/cadence/bridge/`)

- **12-Primitive Elementary Interaction Unit (`EIU`) Segmentation (`src/cadence/trace/eiu.py`)**: Collapses synchronous $0$–$1\,\text{ms}$ DOM dispatch cascades into **12 cognitive-motor EIU primitives** (`ballistic_seek`, `corrective_glide`, `hover_verify`, `dwell_commit`, `instant_teleport`, `keystroke_flow`, `keystroke_rollover`, `edit_backtrack`, `programmatic_fill`, `scroll_scan`, `focus_switch`, `planner_stall`) embedded in an 8-dimensional phase space $s_k \in \mathbb{R}^8$.
- **Theorem 1 (Exact $\mathcal{O}(Td^2)$ Irregular-Time Anisotropic Brownian Bridge Factorization)**: Exploits the symmetric scalar tridiagonal inverse of the pinned Wiener temporal covariance $[\Omega_u]_{i,j} = \min(u_i, u_j) - u_i u_j$ to evaluate exact matrix-normal bridge log-densities ($\mathcal{O}(Td^2)$, i.e., $\mathcal{O}(T)$ linear in $T$ for fixed $d=8$, and $\mathcal{O}(Td)$ for diagonal $\Sigma$) and closed-form trace-preserving shrinkage MLE $\hat{\Sigma}_{\gamma_s} \succ 0$, achieving a **$323.99\times$ speedup** at $T=1024$.
- **Multiscale Bridge Discrepancy ($d_b = 38$)**: Evaluates standardized bridge log-densities across Episode, Sub-goal ($W_{\text{sub}}=6$), and Micro ($W_{\text{mic}}=3$) horizons, combining $\Delta_{\text{ms}}(\tau) = \bar{\ell}_{\text{micro}}(\tau) - \ell_{\text{episode}}(\tau)$ with 28 Fitts, jerk, rollover, and cognitive-tempo descriptors.

### 2. Recursive Cognitive-Interaction Motif Hypergraph (`RC-IMH`, `src/cadence/motif/`)

- Maps each EIU onto five cognitive roles $\mathcal{R} = \{\texttt{P}, \texttt{S}, \texttt{V}, \texttt{C}, \texttt{R}\}$ (Plan, Seek, Verify, Commit, Revise) and parses episodes into a **three-level Recursive Interaction Hypergraph** (`Leaf EIUs -> 4 Sub-Goal Clause Types [verified_commit, direct_teleport, exploratory_scan, repair_cycle] -> Page-Epoch Workflow Uber-Edges`) lifted to its directed **Levi graph**.
- Extracts a **44-dimensional** timing-invariant representation ($d_m = 44$) comprising **18 canonical Single-Triad and Clause-Transition motifs** weighted by training inverse task frequency (`MF-ITF`), **Weighted Hierarchical Depth (`WHD`)**, two-hop Levi stationary readouts, and normalized **Role-Trigram Homogenization Entropy** $H_{\text{role}}(\tau)$ over $|\mathcal{R}|^3 = 125$.

### 3. Orthogonal Causal Task-Deconfounding (`OCTD`, `src/cadence/deconfound/`)

- **Theorem 2 (Generalized Contrast Task-Null Contraction)**: Forms within-actor environment scatter $S_{E\mid A}$ and within-environment actor scatter $S_{A\mid E}$ over $p = d_b + d_m = 82$ standardized features, contracting principal positive eigenvectors of $C_\gamma = S_{E\mid A} - \gamma S_{A\mid E}$ via $P_{\text{orth}}$ while fixing $\operatorname{span}(U_r)^\perp$ (including the entire non-positive actor-dominant eigenspace) elementwise.
- **Dual-Geometry Fusion**: Feeds subspace-contracted features $P_{\text{orth}} z$ to a gated two-tower `DeconfoundedBridgeMotifNet` (`GRL` + `SupCon`, $d_{\text{lat}}=32$) while feeding coordinate-masked unrotated features ($\operatorname{diag}(P_{\text{orth}})_j < \tau_{\text{tree}}$ zeroed) to `XGBoost`, cutting empirical RBF-HSIC task confounding by **92.13%**.

### 4. Selective Test-Time Calibration & Change-Point Auditing (`STTC-CPA`, `src/cadence/calibration/`)

- **Selective Test-Time Calibration (`sttc.py`)**: Class-balanced temperature scaling with target-batch dispersion matching and low-entropy anchor covariate-drift re-centering.
- **Proposition 1 (Gödel $t$-Norm Split-Conformal Human Reference Manifold Gate)**: Certifies human episodes via $p_{\text{CADENCE}}(\text{H}\mid x) = \min(p_{\text{STTC}}(\text{H}\mid x), g_{\text{conf}}(x))$ at $\alpha_{\text{H}} = 0.0150$ with finite-sample exchangeability guarantees, paired with Mahalanobis-Helmholtz open-set novelty $\nu(x) = \eta \tilde{d}_{\text{Mahal}} + (1-\eta)\tilde{E}_{\text{free}}$ (`openset.py`).
- **Penalized Viterbi Takeover Segmenter (`takeover.py`)**: Scores Dual-Bridge local EIU posteriors and decodes sub-episode `Human <-> Agent` handoffs in $\mathcal{O}(M)$ time with switch penalty $\lambda_{\text{sw}} = 0.72$.
