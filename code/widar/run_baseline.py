"""Baseline: predict torso location from Widar CSI.

Loads one Widar date subset, builds amplitude features, and reports three
splits (random / grouped / cross-domain) so the leakage gap and the true
domain-shift drop are both visible. Saves a confusion-matrix figure per split.

Run:
    uv run python code/widar/run_baseline.py --date 20181115 --rx r1

Expects data unzipped at code/widar/data/<date>/ (gitignored; see README).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.classify import cross_domain_split, grouped_split, random_split  # noqa: E402
from analysis.features import amp_features  # noqa: E402
from widar.loader import load_dir  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="20181115")
    ap.add_argument("--rx", default="r1")
    ap.add_argument("--data", default=str(REPO / "code/widar/data"))
    ap.add_argument("--figdir", default=str(REPO / "figures"))
    args = ap.parse_args()

    date_dir = Path(args.data) / args.date
    if not date_dir.exists():
        sys.exit(f"data dir missing: {date_dir}\nDownload the Widar subset first (see README).")

    insts = load_dir(date_dir, rx=args.rx)
    if not insts:
        sys.exit(f"no instances loaded from {date_dir}")

    X = np.vstack([amp_features(i.csi) for i in insts])
    y = np.array([i.location for i in insts])
    groups = np.array([f"{i.gesture}-{i.location}-{i.orientation}" for i in insts])
    orient = np.array([i.orientation for i in insts])
    print(f"loaded {len(insts)} instances | X {X.shape} | locations {sorted(set(y))}")

    held = sorted(set(orient))[-1]  # hold out the last orientation as the unseen domain
    results = [
        random_split(X, y),
        grouped_split(X, y, groups),
        cross_domain_split(X, y, orient, held),
    ]

    figdir = Path(args.figdir)
    figdir.mkdir(parents=True, exist_ok=True)
    for r in results:
        print(f"{r.regime:>22}: acc={r.accuracy:.3f}  chance={r.chance:.3f}")
        ConfusionMatrixDisplay(r.confusion, display_labels=r.labels).plot()
        plt.title(f"{args.date} {args.rx} — {r.regime}")
        plt.savefig(figdir / f"cm_{args.date}_{args.rx}_{r.regime.split('(')[0]}.png", dpi=120)
        plt.close()

    gap = results[0].accuracy - results[2].accuracy
    print(f"\nrandom -> cross-domain drop: {gap:+.3f}  (the drone problem in miniature)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
