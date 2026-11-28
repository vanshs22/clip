#!/usr/bin/env python3
"""Fit per-profile signal weights from labelled moments (plain numpy logistic regression; no sklearn).
    python scripts/fit_weights.py golden/streams/golden.json -o weights.json     (runs the candidate stage on every entry; slow on long VODs)
    python scripts/fit_weights.py --rows rows.json -o weights.json              (rows from clipper.bench.dataset, saved earlier)
Use the result with CLIPPER_WEIGHTS=weights.json. Reports held-out accuracy (last third of the rows per profile); a profile with fewer than MIN_ROWS rows or
both classes absent is skipped and keeps the hand-set weights. If the references came from viewer clips run with CLIPPER_EXCLUDE_SIGNALS=clips."""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
MIN_ROWS = 40


def fit(rows, l2=1.0, steps=2000, lr=0.5):
    """rows: [{features:{sig:rank}, label}] of ONE profile -> ({signal: weight summing to 1}, held-out accuracy) or None."""
    sigs = sorted({k for r in rows for k in r["features"]})
    y = np.array([r["label"] for r in rows], float)
    if len(rows) < MIN_ROWS or y.min() == y.max() or not sigs:
        return None
    X = np.array([[r["features"].get(k, 0.0) for k in sigs] for r in rows], float)
    cut = int(len(rows) * 2 / 3)
    Xt, yt, Xv, yv = X[:cut], y[:cut], X[cut:], y[cut:]
    w, b = np.zeros(len(sigs)), 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Xt @ w + b)))
        w -= lr * (Xt.T @ (p - yt) / len(yt) + l2 * w / len(yt))
        b -= lr * float((p - yt).mean())
    acc = float(((1 / (1 + np.exp(-(Xv @ w + b))) > 0.5) == yv).mean()) if len(yv) else None
    pos = np.clip(w, 0, None)  # a signal that predicts the opposite is dropped, not given a negative weight
    return ({k: round(float(v / pos.sum()), 3) for k, v in zip(sigs, pos)} if pos.sum() > 0 else None), acc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("golden", nargs="?"), ap.add_argument("--rows"), ap.add_argument("-o", "--out", default="weights.json")
    a = ap.parse_args(argv)
    if a.rows:
        rows = json.loads(Path(a.rows).read_text())
    elif a.golden:
        from clipper import bench
        rows = bench.dataset(a.golden)
    else:
        ap.error("give a golden.json or --rows")
    out = {}
    for prof in sorted({r["profile"] for r in rows}):
        res = fit([r for r in rows if r["profile"] == prof])
        if res and res[0]:
            out[prof] = res[0]
            print(f"{prof}: {res[0]}  held-out accuracy {res[1]}")
        else:
            print(f"{prof}: skipped (fewer than {MIN_ROWS} rows, one class only, or no signal predicted the label): hand-set weights stay")
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {a.out} ({len(out)} profiles)")


if __name__ == "__main__":
    main()
