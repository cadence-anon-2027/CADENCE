"""Deterministic pure-CPU reproducibility verifier for CADENCE-Anonymous-Artifact.

Executes five self-contained verification gates in <20 seconds on CPU with zero GPU,
zero network calls, and zero private external user data required:
  1. Zero-PII Schema & Privacy Gate
  2. Theorem 1 Exactness & Tridiagonal Speedup Gate
  3. RC-IMH Monotonic Clock-Shift Invariance Gate
  4. Theorem 2 OCTD Contraction, Proposition 1 Conformal Gate & Viterbi Takeover Gate
  5. 32,655-Episode Evidence Ledger, py_compile, Pytest & Cryptographic Integrity Gate
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import math
import os
import py_compile
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "src"
for _p in (str(SRC_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jsonschema  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from cadence.bridge.encoder import BRIDGE_FEATURE_NAMES  # noqa: E402
from cadence.bridge.wiener import (  # noqa: E402
    IrregularBrownianBridge,
    dense_bridge_log_density_reference,
)
from cadence.calibration.takeover import BridgeTakeoverSegmenter  # noqa: E402
from cadence.deconfound.hsic import OrthogonalTaskDeconfounder, rbf_hsic  # noqa: E402
from cadence.deconfound.model import CADENCEAuditor  # noqa: E402
from cadence.evaluation.metrics import (  # noqa: E402
    compute_classification_metrics,
    compute_takeover_metrics,
)
from cadence.motif.hypergraph import ROLE_VOCAB  # noqa: E402
from cadence.motif.triad_motifs import (  # noqa: E402
    CANONICAL_TRIAD_MOTIFS,
    MOTIF_FEATURE_NAMES,
    InteractionMotifExtractor,
)
from cadence.schemas import load_schema  # noqa: E402
from cadence.trace.eiu import segment_elementary_units  # noqa: E402
from cadence.trace.ingest import normalize_trace  # noqa: E402
from cadence.trace.privacy import PrivacyViolationError, assert_privacy_clean  # noqa: E402
from cadence.trace.types import EIU_VOCAB, CanonicalEvent, CanonicalTrace  # noqa: E402
from tools.ci import check_versions, scan_secrets, verify_evidence  # noqa: E402


def _make_human_trace(trace_id: str, task_id: str, seed: int) -> CanonicalTrace:
    rng = np.random.default_rng(seed)
    events: list[CanonicalEvent] = []
    t = 0.0
    seq = 0
    x, y = 160.0, 140.0
    for step in range(5):
        tx = float(rng.uniform(180.0, 1080.0))
        ty = float(rng.uniform(120.0, 680.0))
        for k in range(1, 9):
            frac = k / 8.0
            ease = 1.0 - (1.0 - frac) ** 2.2
            nx = x + (tx - x) * ease + float(rng.normal(0.0, 3.0 * (1.0 - frac)))
            ny = y + (ty - y) * ease + float(rng.normal(0.0, 3.0 * (1.0 - frac)))
            t += float(rng.uniform(22.0, 48.0))
            seq += 1
            events.append(CanonicalEvent(seq=seq, t_ms=t, event_type="pointermove", x=nx, y=ny, dx=nx - x, dy=ny - y))
            x, y = nx, ny
        t += float(rng.uniform(95.0, 210.0))
        seq += 1
        events.append(CanonicalEvent(seq=seq, t_ms=t, event_type="pointerdown", x=tx, y=ty, button=0))
        t += float(rng.uniform(55.0, 110.0))
        seq += 1
        events.append(CanonicalEvent(seq=seq, t_ms=t, event_type="pointerup", x=tx, y=ty, button=0))
        t += 4.0
        seq += 1
        events.append(CanonicalEvent(seq=seq, t_ms=t, event_type="click", x=tx, y=ty, button=0))
        if step % 2 == 1:
            for ch_idx in range(4):
                t += float(rng.uniform(65.0, 145.0))
                hold = float(rng.uniform(60.0, 130.0))
                seq += 1
                events.append(
                    CanonicalEvent(
                        seq=seq,
                        t_ms=t,
                        event_type="keydown",
                        key_class="correction" if ch_idx == 2 else "alnum",
                        hold_ms=hold,
                    )
                )
                seq += 1
                events.append(CanonicalEvent(seq=seq, t_ms=t + hold * 0.7, event_type="keyup", key_class="alnum"))
        else:
            t += float(rng.uniform(80.0, 180.0))
            seq += 1
            events.append(CanonicalEvent(seq=seq, t_ms=t, event_type="scroll", scroll_y=240.0, scroll_pct=35.0))
    return CanonicalTrace(
        trace_id=trace_id,
        events=events,
        viewport_w=1280.0,
        viewport_h=800.0,
        actor_type="human",
        actor_family="Human",
        task_id=task_id,
        participant_group=f"h-{seed}",
    )


def _make_agent_trace(trace_id: str, task_id: str, seed: int, *, bspline: bool = False) -> CanonicalTrace:
    rng = np.random.default_rng(seed)
    events: list[CanonicalEvent] = []
    t = 0.0
    seq = 0
    x, y = 640.0, 400.0
    for step in range(5):
        t += float(rng.uniform(1400.0, 2900.0))
        tx = float(math.floor(rng.uniform(200.0, 1000.0)))
        ty = float(math.floor(rng.uniform(150.0, 650.0)))
        if bspline:
            for k in range(1, 7):
                u = k / 6.0
                s_u = 10.0 * (u**3) - 15.0 * (u**4) + 6.0 * (u**5)
                nx = x + (tx - x) * s_u
                ny = y + (ty - y) * s_u
                t += 28.0
                seq += 1
                events.append(
                    CanonicalEvent(seq=seq, t_ms=t, event_type="pointermove", x=nx, y=ny, dx=nx - x, dy=ny - y)
                )
                x, y = nx, ny
        seq += 1
        t += 6.0
        events.append(CanonicalEvent(seq=seq, t_ms=t, event_type="pointerdown", x=tx, y=ty, button=0))
        seq += 1
        t += 3.0
        events.append(CanonicalEvent(seq=seq, t_ms=t, event_type="pointerup", x=tx, y=ty, button=0))
        seq += 1
        t += 1.0
        events.append(CanonicalEvent(seq=seq, t_ms=t, event_type="click", x=tx, y=ty, button=0))
        x, y = tx, ty
        if step == 2:
            for _ in range(5):
                t += 12.0
                seq += 1
                events.append(CanonicalEvent(seq=seq, t_ms=t, event_type="keydown", key_class="alnum", hold_ms=2.0))
                seq += 1
                events.append(CanonicalEvent(seq=seq, t_ms=t + 2.0, event_type="input"))
    return CanonicalTrace(
        trace_id=trace_id,
        events=events,
        viewport_w=1280.0,
        viewport_h=800.0,
        actor_type="agent",
        actor_family="CUA-Bot",
        task_id=task_id,
        participant_group=f"a-{seed}",
    )


def check_1_schema_and_privacy() -> dict[str, Any]:
    traces_dir = ROOT / "examples" / "traces"
    trace_files = sorted(traces_dir.glob("*.json"))
    assert len(trace_files) >= 4, f"Expected >=4 sample traces, found {len(trace_files)}"

    validated: list[str] = []
    for tf in trace_files:
        payload = json.loads(tf.read_text(encoding="utf-8"))
        schema_ver = str(payload.get("schema_version") or payload.get("metadata", {}).get("schema_version") or "")
        assert schema_ver in {"cadence-trace-v2", "cui-trace-v2", "cui-trace-v1"}, f"Unexpected schema {schema_ver}"
        schema = load_schema(schema_ver)
        validator = jsonschema.Draft202012Validator(schema)
        errs = [e.message for e in validator.iter_errors(payload)]
        assert not errs, f"Schema validation failed on {tf.name}: {errs}"
        assert_privacy_clean(payload)
        tr = normalize_trace(payload)
        units = segment_elementary_units(tr)
        assert len(tr.events) >= 1 and len(units) >= 1, f"Empty trace/units on {tf.name}"
        validated.append(tf.name)

    # Verify fail-closed PII rejection
    for bad_payload in (
        {"trace_id": "leak-1", "events": [{"typed_text": "secret"}]},
        {"trace_id": "leak-2", "url": "https://example.org/login?token=xyz", "events": []},
    ):
        tripped = False
        try:
            assert_privacy_clean(bad_payload)
        except PrivacyViolationError:
            tripped = True
        assert tripped, "Privacy guard failed to reject PII payload"

    return {"status": "PASS", "validated_traces": validated}


def check_2_theorem1_bridge() -> dict[str, Any]:
    rng = np.random.default_rng(42)
    d = 8
    ref_trajs = [
        (rng.normal(size=(40, d)), np.cumsum(rng.exponential(scale=120.0, size=40)))
        for _ in range(30)
    ]
    bridge = IrregularBrownianBridge(shrinkage=1e-2).fit(ref_trajs)
    assert bridge.sigma_ is not None
    eigvals = np.linalg.eigvalsh(bridge.sigma_)
    min_eig = float(np.min(eigvals))
    assert min_eig > 0.0, f"Shrinkage covariance not positive definite: min_eig={min_eig}"

    max_diff = 0.0
    speedups: dict[str, float] = {}
    for t_len in (64, 256, 512):
        states = np.cumsum(rng.normal(scale=0.15, size=(t_len + 1, d)), axis=0)
        ts = np.cumsum(rng.uniform(8.0, 450.0, size=t_len + 1))

        t0 = time.perf_counter()
        fast_reps = 10
        for _ in range(fast_reps):
            fast_ll = bridge.score_trajectory(states, ts)["bridge_log_density"]
        dt_fast = (time.perf_counter() - t0) / fast_reps

        dense_reps = 4 if t_len == 64 else (2 if t_len == 256 else 1)
        t1 = time.perf_counter()
        dense_ll = 0.0
        for _ in range(dense_reps):
            dense_ll = dense_bridge_log_density_reference(states, ts, bridge.sigma_)
        dt_dense = (time.perf_counter() - t1) / dense_reps

        diff = abs(fast_ll - dense_ll)
        max_diff = max(max_diff, diff)
        assert diff < 1e-12, f"Theorem 1 log-density mismatch at T={t_len}: {diff}"
        speedups[f"T={t_len}"] = round(dt_dense / max(1e-9, dt_fast), 2)

    assert speedups["T=512"] > 5.0, f"Expected substantial speedup at T=512, got {speedups['T=512']}"
    return {
        "status": "PASS",
        "d": d,
        "sigma_min_eigenvalue": round(min_eig, 8),
        "max_abs_log_density_diff": float(f"{max_diff:.3e}"),
        "speedups_x": speedups,
    }


def check_3_rc_imh_clock_invariance() -> dict[str, Any]:
    human_raw = json.loads((ROOT / "examples" / "traces" / "human_session.json").read_text(encoding="utf-8"))
    tr_sample = normalize_trace(human_raw)
    tr_synth = _make_human_trace("h-clock", "Shopping", seed=17)

    ext = InteractionMotifExtractor().fit([tr_sample, tr_synth])

    max_inf_norm = 0.0
    for base_tr in (tr_sample, tr_synth):
        u_orig = segment_elementary_units(base_tr)
        x_orig = ext.transform_one(base_tr, u_orig)
        assert x_orig.shape == (44,)

        # 1) Order- & EIU-preserving nonlinear monotonic event-clock warping
        warped_events = [
            CanonicalEvent(
                seq=e.seq,
                t_ms=45.0 + 1.015 * e.t_ms + 1.2 * math.log1p(0.005 * e.t_ms),
                event_type=e.event_type,
                x=e.x,
                y=e.y,
                dx=e.dx,
                dy=e.dy,
                scroll_x=e.scroll_x,
                scroll_y=e.scroll_y,
                scroll_pct=e.scroll_pct,
                button=e.button,
                key_class=e.key_class,
                key_token=e.key_token,
                hold_ms=e.hold_ms,
                repeat=e.repeat,
                dom_depth=e.dom_depth,
                tag_role=e.tag_role,
                is_link=e.is_link,
                page_epoch=e.page_epoch,
            )
            for e in base_tr.events
        ]
        tr_warped = CanonicalTrace(
            trace_id=base_tr.trace_id + "-warped",
            events=warped_events,
            viewport_w=base_tr.viewport_w,
            viewport_h=base_tr.viewport_h,
        )
        u_warped = segment_elementary_units(tr_warped)
        assert [u.kind for u in u_orig] == [u.kind for u in u_warped], "EIU sequence altered under mild clock shift"
        x_warped = ext.transform_one(tr_warped, u_warped)
        max_inf_norm = max(max_inf_norm, float(np.max(np.abs(x_orig - x_warped))))

        # 2) Strong nonlinear power-law monotonic clock warping on EIU timestamps
        from dataclasses import replace

        u_power = [
            replace(
                u,
                t_start_ms=120.0 + (u.t_start_ms**1.28) + 35.0 * math.log1p(u.t_start_ms),
                t_end_ms=120.0 + (u.t_end_ms**1.28) + 35.0 * math.log1p(u.t_end_ms),
            )
            for u in u_orig
        ]
        x_power = ext.transform_one(base_tr, u_power)
        max_inf_norm = max(max_inf_norm, float(np.max(np.abs(x_orig - x_power))))

    assert max_inf_norm < 1e-15, f"RC-IMH clock-shift invariance violated: max_inf_norm={max_inf_norm}"
    return {"status": "PASS", "rc_imh_dim": 44, "max_inf_norm_diff": max_inf_norm}


def check_4_octd_conformal_and_takeover() -> dict[str, Any]:
    # Part A: Theorem 2 OCTD directional contraction, orthogonal preservation & RBF-HSIC drop
    rng = np.random.default_rng(42)
    n_syn, p_dim = 180, 82
    actor = np.array([i % 2 for i in range(n_syn)], dtype=np.int64)
    env = np.array([i % 3 for i in range(n_syn)], dtype=np.int64)
    x = rng.normal(0.0, 0.35, size=(n_syn, p_dim))
    x[:, 0] += 2.6 * actor
    x[:, 1] -= 2.2 * actor
    x[:, 4] += 4.5 * (env == 0)
    x[:, 5] -= 4.2 * (env == 1)
    x[:, 6] += 3.9 * (env == 2)

    octd = OrthogonalTaskDeconfounder(orth_strength=0.85, actor_preserve_gamma=0.50, max_null_rank=12).fit(
        x, actor, env
    )
    assert octd.proj_matrix_ is not None and octd.null_basis_ is not None and octd.mean_ is not None and octd.scale_ is not None
    u_r = octd.null_basis_
    p_orth = octd.proj_matrix_
    assert u_r.shape[1] >= 1, "Expected >=1 confounded contrast direction"

    z = np.clip((x - octd.mean_) / octd.scale_, -8.0, 8.0)
    s_ea = np.zeros((p_dim, p_dim), dtype=np.float64)
    w_tot = 0.0
    for a_val in np.unique(actor):
        z_a = z[actor == a_val]
        e_a = env[actor == a_val]
        mu_a = np.mean(z_a, axis=0)
        for e_val in np.unique(e_a):
            z_ae = z_a[e_a == e_val]
            diff = (np.mean(z_ae, axis=0) - mu_a)[:, None]
            s_ea += float(z_ae.shape[0]) * (diff @ diff.T)
            w_tot += float(z_ae.shape[0])
    s_ea /= w_tot

    s_ea_after = p_orth @ s_ea @ p_orth
    for j in range(u_r.shape[1]):
        uj = u_r[:, j]
        before_sc = float(uj.T @ s_ea @ uj)
        after_sc = float(uj.T @ s_ea_after @ uj)
        assert after_sc < before_sc, f"Direction {j} not contracted: {after_sc} >= {before_sc}"

    # Basis for span(U_r)^perp via SVD of (I - U_r U_r^T)
    proj_perp = np.eye(p_dim) - (u_r @ u_r.T)
    u_svd, s_svd, _ = np.linalg.svd(proj_perp)
    v_perp = u_svd[:, s_svd > 0.5]
    perp_perturbation = float(np.max(np.abs((p_orth @ v_perp) - v_perp)))
    assert perp_perturbation < 1e-12, f"Perturbation on span(U_r)^perp exceeded 1e-12: {perp_perturbation}"

    hsic_before = rbf_hsic(z, env, seed=42)
    z_orth = octd.transform(x, adaptive_center=False)
    hsic_after = rbf_hsic(z_orth, env, seed=42)
    assert hsic_after < 0.5 * hsic_before, f"RBF-HSIC did not contract: {hsic_before} -> {hsic_after}"

    # Part B: Proposition 1 Conformal Human Gate & End-to-End CADENCEAuditor
    tasks = ("Shopping", "Flight-booking", "Forums")
    tr_humans = [_make_human_trace(f"tr-h-{i}", tasks[i % 3], seed=10 + i) for i in range(24)]
    tr_agents = [_make_agent_trace(f"tr-a-{i}", tasks[i % 3], seed=200 + i, bspline=(i % 2 == 1)) for i in range(24)]
    train_traces = tr_humans + tr_agents
    y_train = np.array([0] * 24 + [1] * 24, dtype=np.int64)

    auditor = CADENCEAuditor(epochs=6, seed=42).fit(train_traces, y_train, human_class=0)
    assert auditor.human_manifold_ is not None, "Split-conformal human manifold gate was not initialized"

    te_humans = [_make_human_trace(f"te-h-{i}", tasks[i % 3], seed=500 + i) for i in range(16)]
    te_agents = [_make_agent_trace(f"te-a-{i}", tasks[i % 3], seed=700 + i, bspline=True) for i in range(16)]
    probs_eval = auditor.predict_proba(te_humans + te_agents)
    y_eval = np.array([0] * 16 + [1] * 16, dtype=np.int64)
    human_coverage = float(np.mean(probs_eval[:16, 0] >= 0.5))
    eval_ba = compute_classification_metrics(y_eval, probs_eval)["ba"]
    assert human_coverage >= 0.90, f"Conformal human coverage too low: {human_coverage}"
    assert eval_ba >= 0.90, f"End-to-end BA against B-spline mimicry too low: {eval_ba}"

    # Part C: Penalized Viterbi Takeover Localization on examples/traces/coexec_handoff.json
    coexec_payload = json.loads((ROOT / "examples" / "traces" / "coexec_handoff.json").read_text(encoding="utf-8"))
    coexec_tr = normalize_trace(coexec_payload)
    tk_agents = [_make_agent_trace(f"tk-a-{i}", "Flight-booking", seed=50 + i, bspline=False) for i in range(8)]
    seg = BridgeTakeoverSegmenter(window_units=3, switch_penalty=0.72, min_segment_units=2).fit(
        tr_humans[:8], tk_agents
    )
    tk_res = seg.audit_trace(coexec_tr)
    pred_ev_switches = [
        int(i)
        for i in range(1, len(coexec_tr.events))
        if tk_res.event_actor_states[i] != tk_res.event_actor_states[i - 1]
    ]
    tk_met = compute_takeover_metrics(
        np.array(coexec_tr.step_actor_labels, dtype=np.int64),
        tk_res.event_actor_states,
        coexec_tr.ground_truth_switches,
        pred_ev_switches,
        tolerance_events=3,
    )
    assert tk_met["temporal_iou"] >= 0.85 and tk_met["frame_acc"] >= 0.90, f"Takeover localization degraded: {tk_met}"

    return {
        "status": "PASS",
        "octd_perp_perturbation": float(f"{perp_perturbation:.3e}"),
        "rbf_hsic_before": round(hsic_before, 6),
        "rbf_hsic_after": round(hsic_after, 6),
        "conformal_human_coverage": round(human_coverage, 4),
        "bspline_eval_ba": round(eval_ba, 4),
        "coexec_handoff_iou": round(tk_met["temporal_iou"], 4),
        "coexec_detected_switches": pred_ev_switches,
    }


def _cleanup_caches() -> None:
    for name in (".hypothesis", ".pytest_cache"):
        p = ROOT / name
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
    for pc in list(ROOT.rglob("__pycache__")):
        shutil.rmtree(pc, ignore_errors=True)


def check_5_evidence_tests_and_integrity() -> dict[str, Any]:
    # 1. Evidence ledger & episode sum = 32,655
    ev_errors = verify_evidence.verify_results(ROOT)
    assert not ev_errors, f"verify_evidence failed: {ev_errors}"

    res_dir = ROOT / "benchmarks" / "results"
    ar = json.loads((res_dir / "cadence_arena_2027.json").read_text(encoding="utf-8"))
    fp = json.loads((res_dir / "fp_agent_7728.json").read_text(encoding="utf-8"))
    ka = json.loads((res_dir / "known_actions_14llm.json").read_text(encoding="utf-8"))
    co = json.loads((res_dir / "coexec_and_ablations.json").read_text(encoding="utf-8"))

    ep_arena = int(ar["n_total_agent_regime_episodes"]) + int(ar["n_matched_human_episodes"])
    ep_fp = int(fp["n_total_sessions"])
    ep_ka = int(ka["n_valid_episodes"])
    ep_co = int(co["coexec_n_episodes"])
    total_eps = ep_arena + ep_fp + ep_ka + ep_co
    assert (ep_arena, ep_fp, ep_ka, ep_co, total_eps) == (624, 7728, 23103, 1200, 32655), (
        f"Episode count mismatch: {(ep_arena, ep_fp, ep_ka, ep_co, total_eps)}"
    )

    # Cross-check headline manuscript numbers
    assert round(100.0 * ar["evasion_detection_results"]["CADENCE"]["darkagent_behavium"]["ba"], 2) == 96.45
    assert round(100.0 * ar["evasion_detection_results"]["CADENCE"]["ghost_bspline"]["ba"], 2) == 97.92
    assert round(100.0 * fp["loafo_x_loto_21cell"]["CADENCE"]["macro_avg_21_cells"]["ba"], 2) == 99.03
    assert round(100.0 * fp["loafo_x_loto_21cell"]["CADENCE"]["macro_avg_21_cells"]["ece"], 2) == 0.63
    assert round(100.0 * fp["loto_binary"]["CADENCE"]["macro_avg"]["ece"], 2) == 0.78
    assert round(100.0 * fp["loafo_openset_auroc_cadence"]["macro_avg"], 2) == 97.93
    assert round(fp["causal_deconfounding_audit"]["hsic_reduction_pct"], 2) == 92.13
    assert round(100.0 * ka["cross_task_14way"]["2wikimultihop_to_frames"]["CADENCE"]["macro_f1"], 2) == 53.95
    assert round(100.0 * ka["indomain_14way"]["webshop"]["CADENCE"]["macro_f1"], 2) == 80.47
    assert round(100.0 * ka["timing_delay_perturbation_sweep"]["CADENCE"]["500"]["macro_f1"], 2) == 62.37
    assert round(100.0 * co["coexec_results"]["CADENCE-CPA (Full)"]["overall"]["temporal_iou"], 2) == 85.31
    assert round(100.0 * co["coexec_results"]["CADENCE-CPA (Full)"]["overall"]["switch_f1_at_tol"], 2) == 78.91
    assert round(co["theorem1_complexity_scaling"]["1024"]["speedup_x"], 2) == 323.99

    # 2. Frozen hyperparameter manifest check
    cfg = json.loads((ROOT / "configs" / "default_hyperparameters.json").read_text(encoding="utf-8"))
    expected_cfg = {
        "d": 8,
        "d_b": len(BRIDGE_FEATURE_NAMES),
        "d_m": len(MOTIF_FEATURE_NAMES),
        "p": len(BRIDGE_FEATURE_NAMES) + len(MOTIF_FEATURE_NAMES),
        "W_sub": 6,
        "W_mic": 3,
        "gamma": 0.50,
        "r_max": 12,
        "tau_0": 0.05,
        "tau_tree": 0.50,
        "d_lat": 32,
        "beta": 0.45,
        "alpha_H": 0.0150,
        "kappa": 3.00,
        "eta": 0.65,
        "lambda_sw": 0.72,
    }
    for k, v in expected_cfg.items():
        assert cfg.get(k) == v, f"Hyperparameter mismatch on {k}: {cfg.get(k)} != {v}"
    assert len(EIU_VOCAB) == 12 and len(ROLE_VOCAB) == 5 and len(CANONICAL_TRIAD_MOTIFS) == 18

    # 3. Version & secret hygiene
    ver_problems = check_versions.check(ROOT)
    assert not ver_problems, f"Version parity check failed: {ver_problems}"

    all_rel_files = [
        f.relative_to(ROOT)
        for f in sorted(ROOT.rglob("*"))
        if f.is_file() and ".git" not in f.parts and "__pycache__" not in f.parts
    ]
    secret_hits = scan_secrets.scan_paths(ROOT, all_rel_files)
    assert not secret_hits, f"Secret scanner tripped: {secret_hits}"

    # 4. py_compile across all staged .py files into an isolated temp directory
    py_files = [f for f in sorted(ROOT.rglob("*.py")) if ".git" not in f.parts and "__pycache__" not in f.parts]
    pt_out_buf = io.StringIO()
    pt_err_buf = io.StringIO()
    prev_cwd = Path.cwd()
    prev_hyp = os.environ.get("HYPOTHESIS_STORAGE_DIRECTORY")
    with tempfile.TemporaryDirectory() as tmp_dir:
        for idx, pf in enumerate(py_files):
            py_compile.compile(str(pf), cfile=str(Path(tmp_dir) / f"m_{idx}.pyc"), doraise=True)

        # 5. Full pytest suite across all 8 test modules (in-process to avoid duplicate cold-import overhead)
        os.environ["HYPOTHESIS_STORAGE_DIRECTORY"] = str(Path(tmp_dir) / "hyp_storage")
        try:
            os.chdir(str(ROOT))
            with contextlib.redirect_stdout(pt_out_buf), contextlib.redirect_stderr(pt_err_buf):
                pt_code = int(pytest.main(["-q", "-p", "no:cacheprovider", "tests"]))
        finally:
            os.chdir(str(prev_cwd))
            if prev_hyp is None:
                os.environ.pop("HYPOTHESIS_STORAGE_DIRECTORY", None)
            else:
                os.environ["HYPOTHESIS_STORAGE_DIRECTORY"] = prev_hyp
    _cleanup_caches()
    pt_stdout = pt_out_buf.getvalue()
    pt_stderr = pt_err_buf.getvalue()
    assert pt_code == 0, f"pytest failed (exit={pt_code}):\nSTDOUT:\n{pt_stdout}\nSTDERR:\n{pt_stderr}"

    # 6. Technical Report PDF presence, metadata, and generic path hygiene check
    pdf_path = ROOT / "CADENCE_Technical_Report.pdf"
    assert pdf_path.is_file(), "Missing CADENCE_Technical_Report.pdf"
    pdf_bytes = pdf_path.read_bytes()
    assert len(pdf_bytes) > 100_000, f"CADENCE_Technical_Report.pdf unexpectedly small: {len(pdf_bytes)}"
    pdf_lower = pdf_bytes.lower()
    for engine_banner in (b"ptex.fullbanner", b"miktex", b"tex live"):
        assert engine_banner not in pdf_lower, f"TeX engine banner found in PDF: {engine_banner!r}"
    try:
        import pymupdf as fitz  # type: ignore[import-not-found]

        with fitz.open(str(pdf_path)) as doc:
            meta = doc.metadata or {}
            for mk in ("title", "author", "creator", "producer"):
                assert not meta.get(mk), f"Non-empty PDF metadata {mk}={meta.get(mk)!r}"
            assert not doc.get_xml_metadata(), "Non-empty PDF XMP metadata"
    except ImportError:
        pass

    for rel_f in all_rel_files:
        if rel_f.suffix.lower() in {".py", ".md", ".toml", ".json", ".js", ".mjs", ".html", ".css"}:
            if rel_f.as_posix() == "verify_artifact.py":
                continue
            txt_sample = (ROOT / rel_f).read_text(encoding="utf-8", errors="replace")
            assert "/Users/" not in txt_sample and "C:\\Users\\" not in txt_sample, (
                f"Host user path found in {rel_f.as_posix()}"
            )

    # 7. SHA256SUMS.txt verification (if populated)
    sha_file = ROOT / "SHA256SUMS.txt"
    verified_hashes = 0
    if sha_file.is_file():
        for raw_line in sha_file.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(None, 1)
            assert len(parts) == 2, f"Malformed SHA256SUMS entry: {line!r}"
            expected_hex, rel_path = parts[0], parts[1].strip()
            if rel_path == "SHA256SUMS.txt":
                continue
            target = ROOT / rel_path
            assert target.is_file(), f"SHA256SUMS references missing file: {rel_path}"
            actual_hex = hashlib.sha256(target.read_bytes()).hexdigest()
            assert actual_hex == expected_hex, f"SHA-256 mismatch on {rel_path}: {actual_hex} != {expected_hex}"
            verified_hashes += 1

    return {
        "status": "PASS",
        "total_benchmark_episodes": total_eps,
        "compiled_python_files": len(py_files),
        "pytest_summary": pt_stdout.strip().splitlines()[-1] if pt_stdout.strip() else "passed",
        "pdf_bytes": len(pdf_bytes),
        "sha256_entries_verified": verified_hashes,
    }


def main() -> int:
    t0 = time.perf_counter()
    try:
        report = {
            "artifact": "CADENCE-Anonymous-Artifact",
            "check_1_zero_pii_schema_and_privacy": check_1_schema_and_privacy(),
            "check_2_theorem1_exactness_and_speedup": check_2_theorem1_bridge(),
            "check_3_rc_imh_clock_invariance": check_3_rc_imh_clock_invariance(),
            "check_4_theorem2_conformal_and_takeover": check_4_octd_conformal_and_takeover(),
            "check_5_evidence_pytest_and_integrity": check_5_evidence_tests_and_integrity(),
        }
    finally:
        _cleanup_caches()

    elapsed = round(time.perf_counter() - t0, 3)
    report["elapsed_seconds"] = elapsed
    report["verdict"] = "ALL_CHECKS_PASSED"
    print(json.dumps(report, indent=2))
    print("ALL_CHECKS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
