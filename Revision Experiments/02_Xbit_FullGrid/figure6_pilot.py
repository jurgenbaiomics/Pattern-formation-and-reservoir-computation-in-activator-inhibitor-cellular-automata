#!/usr/bin/env python3
"""Figure 6 corrected X-bit PILOT (eight challenge/family cases; NOT a full run).

Reuses the source-verified fresh_xmem.py CA dynamics and held-out readout.
Only parameterises the original 20/60 horizon and 30%/60% write conditions.
No historical W_d scores or Figure 6 curves are inferred from this pilot.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from fresh_xmem import (Protocol, Config, all_sequences, standard_folds,
                        inject_overwrite, update, heldout_memory,
                        schedule as xmem_schedule, masks_for_seed, episode_features,
                        SIGNS, DISTRACTOR, CUE)

PILOT_SEED = 33001
# One fixed geometry, one gain/relaxation per family; NOT tuned on outcomes.
PILOT_SETTINGS = (
    Config("sig_G03_t3.0", "sigmoid", 3.0, "G03", 1, 4, 0.9, 0.1),
    Config("ste_G03_t0.8", "step", 0.8, "G03", 1, 4, 0.9, 0.1),
)
CHALLENGES = ((20, 0.30), (20, 0.60), (60, 0.30), (60, 0.60))


def make_schedule(horizon: int) -> tuple[np.ndarray, np.ndarray, int]:
    """20 means 19 distractors; 60 means 59, as current Methods state."""
    assert horizon in (20, 60)
    bits = all_sequences()  # 32 episodes, five bits each
    n_distractors = horizon - 1
    cue_step = 5 + n_distractors
    output_start = cue_step + 1
    tokens = np.zeros((output_start + 5, 32, 4), dtype=np.int8)
    for t in range(5):
        tokens[t] = np.asarray([SIGNS[int(b)] for b in bits[:, t]], dtype=np.int8)
    tokens[5:cue_step] = DISTRACTOR
    tokens[cue_step] = CUE
    tokens[output_start:] = DISTRACTOR
    assert tokens.shape[0] == (30 if horizon == 20 else 70)
    return tokens, bits, output_start


def fixed_sites(p: Protocol, seed: int, write_fraction: float) -> np.ndarray:
    """Legacy site-count convention; same seeded projection across tokens/episodes."""
    n = p.side * p.side
    count = 4 * (int(int(write_fraction * n) / 4) + 1)
    if count > n:
        raise ValueError("Injection count exceeds lattice")
    return np.random.default_rng(p.input_mask_seed + seed).permutation(n)[:count].astype(np.int32)


def simulate(cfg: Config, p: Protocol, tokens: np.ndarray, sites: np.ndarray,
             output_start: int, input_enabled: bool = True) -> tuple[np.ndarray, np.ndarray]:
    n_ep = tokens.shape[1]
    pool_side = p.side // p.pooled_block
    width = pool_side * pool_side
    x = np.zeros((n_ep, p.side, p.side), dtype=np.float64)  # explicit episode reset
    delayed = np.empty((n_ep, 5, width), dtype=np.float32)
    immediate = np.empty_like(delayed)
    mask = np.broadcast_to(sites, (n_ep, len(sites)))
    for t in range(tokens.shape[0]):
        batch = tokens[t] if input_enabled else np.zeros_like(tokens[t])
        inject_overwrite(x, batch, mask)
        for _ in range(p.reservoir_updates_per_token):
            x = update(x, cfg)
        if t < 5 or t >= output_start:
            k = p.pooled_block
            feature = x.reshape(n_ep, pool_side, k, pool_side, k).mean(axis=(2, 4)).reshape(n_ep, width)
            if t < 5:
                immediate[:, t] = feature
            else:
                delayed[:, t - output_start] = feature
    if not (np.isfinite(delayed).all() and np.isfinite(immediate).all()):
        raise RuntimeError("Non-finite reservoir features")
    return delayed, immediate


def predict_folds(features: np.ndarray, labels: np.ndarray,
                  folds: np.ndarray, alpha: float) -> np.ndarray:
    """Same Ridge readout and data split as XMEM-R1-03; retain per-bit predictions."""
    preds = np.empty_like(labels, dtype=np.int8)
    for fold in range(4):
        train = folds != fold
        test = ~train
        scaler = StandardScaler()
        xtrain = scaler.fit_transform(features[train].reshape(-1, features.shape[2]))
        xtest = scaler.transform(features[test].reshape(-1, features.shape[2]))
        ytrain = labels[train].reshape(-1)
        readout = Ridge(alpha=alpha, fit_intercept=True).fit(xtrain, ytrain)
        preds[test] = (readout.predict(xtest) >= 0.5).astype(np.int8).reshape(-1, 5)
    return preds


def run_pilot(out: Path) -> None:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty folder: {out}")
    out.mkdir(parents=True, exist_ok=True)
    p = Protocol(memory_seeds=(PILOT_SEED,))
    folds = standard_folds(p)
    input_src = Path(__file__).with_name("fresh_xmem.py")
    protocol = {
        "label": "FIGURE6-PILOT-v1-NOT-FOR-PUBLICATION",
        "source": "XMEM-R1-03/fresh_xmem.py imported, not modified",
        "source_sha256": hashlib.sha256(input_src.read_bytes()).hexdigest(),
        "side": p.side,
        "updates_per_token": p.reservoir_updates_per_token,
        "ridge_alpha": p.alpha_ridge,
        "pool_block": p.pooled_block,
        "seed": PILOT_SEED,
        "fold_seed": p.fold_seed,
        "folds": folds.tolist(),
        "all_32_words": True,
        "challenge_horizon_write_percent": [f"{h}/{round(100*w)}" for h, w in CHALLENGES],
        "method": "fixed spatial projection per seed, exact 4-bit token overwrite; output windows 5 bits",
        "configurations": [asdict(c) for c in PILOT_SETTINGS],
    }
    (out / "PROTOCOL_PILOT.json").write_text(json.dumps(protocol, indent=2) + "\n")
    # Cross-implementation bridge: at the already-validated 20/40 condition,
    # the generalised schedule/runner MUST reproduce XMEM-R1-03 byte-for-byte.
    legacy_tokens, _ = xmem_schedule()
    bridge_tokens, _, bridge_start = make_schedule(20)
    assert np.array_equal(legacy_tokens, bridge_tokens)
    for bridge_cfg in PILOT_SETTINGS:
        ours = simulate(bridge_cfg, p, bridge_tokens, fixed_sites(p, PILOT_SEED, 0.40), bridge_start)
        frozen = episode_features(bridge_cfg, p, masks_for_seed(p, PILOT_SEED), legacy_tokens)
        assert all(np.array_equal(u, v) for u, v in zip(ours, frozen)), \
            f"20/40 XMEM exact-parity failure: {bridge_cfg.family}"
    print("PASS: 20/40 exact feature parity with frozen XMEM for both families", flush=True)
    raw_dir = out / "raw"
    raw_dir.mkdir()
    rows = []
    for cfg in PILOT_SETTINGS:
        for horizon, write_fraction in CHALLENGES:
            tokens, bits, output_start = make_schedule(horizon)
            sites = fixed_sites(p, PILOT_SEED, write_fraction)
            # Essential input-dependence check: identical mask, different bit tokens.
            chk = np.zeros((2, p.side, p.side))
            inject_overwrite(chk, np.array([[0, 1, 0, 0], [1, 0, 0, 0]], dtype=np.int8),
                             np.broadcast_to(sites, (2, len(sites))))
            assert np.count_nonzero(chk[0] - chk[1]) > 0

            delayed, immediate = simulate(cfg, p, tokens, sites, output_start)
            pred = predict_folds(delayed, bits, folds, p.alpha_ridge)
            probe = predict_folds(immediate, bits, folds, p.alpha_ridge)
            score = float(np.mean(pred == bits))
            # Verify our readout is bit-for-bit identical to the inherited scorer's accuracy.
            reference = heldout_memory(delayed, bits, folds, p)
            assert abs(score - reference["accuracy"]) < 1e-12

            # Negative control: strip all information from input. No CA-rule changes.
            null_features, _ = simulate(cfg, p, tokens, sites, output_start, input_enabled=False)
            null_pred = predict_folds(null_features, bits, folds, p.alpha_ridge)
            null_accuracy = float(np.mean(null_pred == bits))
            assert abs(null_accuracy - 0.5) < 1e-12

            # Label-shuffle control uses identical features but wrong episode/word mapping.
            shuffled = bits[np.random.default_rng(99000 + PILOT_SEED).permutation(32)]
            shuffled_pred = predict_folds(delayed, shuffled, folds, p.alpha_ridge)
            label_shuffle_accuracy = float(np.mean(shuffled_pred == shuffled))

            key = f"{cfg.family}_G03_{horizon}_{round(write_fraction*100)}"
            np.savez_compressed(raw_dir / f"{key}.npz", delayed=delayed, immediate=immediate,
                                true_bits=bits, predictions=pred, immediate_predictions=probe,
                                null_predictions=null_pred, shuffled_bits=shuffled,
                                shuffled_predictions=shuffled_pred, folds=folds, sites=sites,
                                tokens=tokens)
            row = {**asdict(cfg), "challenge": f"{horizon}/{round(write_fraction*100)}",
                   "horizon": horizon, "write_fraction": write_fraction,
                   "distractors": horizon - 1, "tokens_per_episode": len(tokens),
                   "projection_seed": PILOT_SEED, "mask_site_count": len(sites),
                   "delayed_accuracy": score, "immediate_accuracy": float(np.mean(probe == bits)),
                   "no_input_accuracy": null_accuracy,
                   "shuffled_labels_accuracy": label_shuffle_accuracy,
                   "correct_bits": int(np.sum(pred == bits)), "total_bits": bits.size}
            rows.append(row)
            print(f"{cfg.family:7} {row['challenge']:5} delayed={score:.3f} "
                  f"immediate={row['immediate_accuracy']:.3f} no-input={null_accuracy:.3f} "
                  f"shuffled={label_shuffle_accuracy:.3f}", flush=True)
    with (out / "pilot_results.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "PASS_PILOT.json").write_text(json.dumps({"status": "PASS",
        "evaluations": len(rows), "independent_projection_seeds": 1,
        "note": "Engineering pilot only. No confidence intervals or manuscript claims.",
        "criteria": ["32 balanced five-bit words", "held-out folds", "all four horizon/write challenges",
                     "both activation families", "input bit dependence", "no-input=chance",
                     "readout agrees with frozen XMEM scorer", "20/40 exact feature parity with frozen XMEM", "per-bit predictions and features saved"]}, indent=2) + "\n")
    print(f"PASS: {len(rows)} pilot evaluations; results in {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("FIG6_PILOT_OUTPUT"))
    run_pilot(ap.parse_args().out)
