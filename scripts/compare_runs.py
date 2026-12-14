"""Compare experiment runs (e.g. baseline vs experiment 2) over several seeds.

    py scripts\\compare_runs.py ^
        --group baseline=baseline_s42,baseline_s43,baseline_s44 ^
        --group exp2=exp2_s42,exp2_s43,exp2_s44

A run name is a folder under results/ that train_baseline.py wrote (it has metrics.json).
Every run is scored on the original validation videos ("val") and on every other split the
runs have in common (e.g. "extra_val" = held-out less-precise videos). With only a handful of
held-out videos one seed can move the result, so look at the spread (sd) before claiming a
change: a difference smaller than the seed-to-seed spread is not evidence.

Writes results/comparison/: comparison.csv, comparison.png
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
COLORS = ["#257de0", "#f47230", "#00b894"]     # validated categorical slots 1-3
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def load_run(results_dir, run):
    path = results_dir / run / "metrics.json"
    if not path.is_file():
        raise SystemExit(f"metrics.json not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def view(m, split):
    """The numbers of one run on one split, in a common shape."""
    if split == "val":
        return {"acc": m["val_acc"], "video_acc": m.get("val_video_acc", np.nan),
                "macro_f1": m["macro_f1"], "per_class": m["per_class"]}
    e = m["extra_eval"][split]
    return {"acc": e["acc"], "video_acc": e["video_acc"], "macro_f1": e["macro_f1"],
            "per_class": e["per_class"]}


def fmt(values):
    v = np.array(values, dtype=float)
    sd = v.std(ddof=1) if len(v) > 1 else float("nan")
    return v.mean(), sd


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--group", action="append", required=True, metavar="LABEL=run1,run2",
                    help="A group of runs (seeds) with the same setting; repeat (max 3).")
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--out-name", default="comparison")
    args = ap.parse_args()
    if not 1 <= len(args.group) <= 3:
        raise SystemExit("Give 1 to 3 --group entries.")
    results_dir = Path(args.results_dir) if args.results_dir else ROOT / "results"
    if not results_dir.is_dir():
        results_dir = Path.cwd() / "results"

    groups = {}
    for item in args.group:
        if "=" not in item:
            raise SystemExit(f"--group must look like LABEL=run1,run2 , got: {item}")
        label, runs = item.split("=", 1)
        groups[label] = [load_run(results_dir, r.strip()) for r in runs.split(",") if r.strip()]

    common = set.intersection(*[set(m["extra_eval"]) for ms in groups.values() for m in ms])
    splits = ["val"] + sorted(common)
    classes = list(next(iter(groups.values()))[0]["per_class"])
    skipped = set.union(*[set(m["extra_eval"]) for ms in groups.values() for m in ms]) - common
    if skipped:
        print(f"[note] not compared (missing in some runs): {sorted(skipped)}")

    rows = []
    print(f"{'split':<12}{'group':<12}{'runs':>5}{'window acc':>18}{'video acc':>16}{'macro F1':>16}")
    for s in splits:
        for label, ms in groups.items():
            vs = [view(m, s) for m in ms]
            cells = {}
            for key in ("acc", "video_acc", "macro_f1"):
                cells[key] = fmt([v[key] for v in vs])
                rows.append([s, label, key, f"{cells[key][0]:.4f}", f"{cells[key][1]:.4f}",
                             len(vs), ";".join(f"{v[key]:.4f}" for v in vs)])
            for c in classes:
                mu, sd = fmt([v["per_class"][c]["recall"] for v in vs])
                rows.append([s, label, f"recall_{c}", f"{mu:.4f}", f"{sd:.4f}", len(vs),
                             ";".join(f"{v['per_class'][c]['recall']:.4f}" for v in vs)])
            print(f"{s:<12}{label:<12}{len(vs):>5}"
                  + "".join(f"{cells[k][0]:>10.3f} +/-{cells[k][1]:>4.3f}"
                            for k in ("acc", "video_acc", "macro_f1")))
        print()
    print("Per-class recall (mean over runs):")
    print(f"{'split':<12}{'group':<12}" + "".join(f"{c:>12}" for c in classes))
    for s in splits:
        for label, ms in groups.items():
            vs = [view(m, s) for m in ms]
            print(f"{s:<12}{label:<12}" + "".join(
                f"{np.mean([v['per_class'][c]['recall'] for v in vs]):>12.3f}" for c in classes))

    if len(groups) == 2:
        (la, ma), (lb, mb) = list(groups.items())
        print(f"\nChange {lb} minus {la} (window accuracy) vs seed spread:")
        for s in splits:
            a = [view(m, s)["acc"] for m in ma]
            b = [view(m, s)["acc"] for m in mb]
            spread = max(np.std(a, ddof=1) if len(a) > 1 else 0, np.std(b, ddof=1) if len(b) > 1 else 0)
            print(f"  {s:<10} {np.mean(b) - np.mean(a):+.3f}   (larger sd of the two groups: {spread:.3f})")

    out_dir = results_dir / args.out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "comparison.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["split", "group", "metric", "mean", "sd", "n_runs", "values"])
        w.writerows(rows)

    fig, axes = plt.subplots(1, len(splits), figsize=(3.6 * len(splits) + 1.4, 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(0)
    for ax, s in zip(axes, splits):
        for gi, (label, ms) in enumerate(groups.items()):
            accs = np.array([view(m, s)["acc"] for m in ms])
            ax.scatter(gi + rng.uniform(-0.06, 0.06, len(accs)), accs, s=36, color=COLORS[gi],
                       edgecolor="white", linewidth=1.0, zorder=3,
                       label=f"{label} ({len(accs)} runs)" if s == splits[0] else None)
            ax.hlines(accs.mean(), gi - 0.18, gi + 0.18, color=COLORS[gi], linewidth=2, zorder=4)
            ax.annotate(f"{accs.mean():.3f}", (gi + 0.2, accs.mean()), fontsize=9, color=INK2,
                        va="center", ha="left")
        ax.set_title(s, fontsize=11, color=INK, loc="left")
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(list(groups), color=INK2)
        ax.set_xlim(-0.5, len(groups) - 0.2)
        ax.set_ylim(0, 1.05)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bbbbbb")
        ax.tick_params(colors=INK2, length=0)
    axes[0].set_ylabel("Window accuracy", color=INK2)
    axes[0].legend(frameon=False, fontsize=9, loc="lower left", labelcolor=INK)
    fig.suptitle("Accuracy by evaluation set (dot = one seed, bar = mean)", fontsize=12,
                 color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(out_dir / "comparison.png", dpi=150, facecolor="white")
    plt.close(fig)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
