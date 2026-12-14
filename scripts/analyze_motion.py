"""Measure elbow bend, trunk lean and trunk twist of every video, and compare video sets.

This is the evidence that the extra videos really contain less precise (smaller) movements,
and how much their elbow / trunk angles vary. Use it in the dataset section of the report.

    py scripts\\analyze_motion.py --set train=data\\raw_keypoints ^
                                  --set subtle=data\\raw_keypoints_subtle

Per video (computed from the same 8 joints and resampling the model uses):
    elbow_flexion_peak_deg  180 - smallest elbow angle of the ACTIVE arm (0 = straight arm)
    elbow_range_deg         largest minus smallest elbow angle of the active arm
    trunk_lean_peak_deg     largest tilt of the shoulder-centre/hip-centre line away from
                            vertical, relative to the first 0.5 s (standing still)
    trunk_twist_peak_deg    largest rotation of the shoulder line against the hip line
                            (seen from above), relative to the first 0.5 s
The active arm is the arm whose wrist travels farther. These are rough estimates from
MediaPipe 3D keypoints (depth is the noisiest axis): compare sets, do not quote them as
clinical angles.

Writes results/motion_analysis/: motion_by_video.csv, motion_summary.csv, motion_comparison.png
"""
import argparse
import csv
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from build_dataset import NAME_RE, fill_and_resample, to_sequence

ROOT = Path(__file__).resolve().parent.parent
LS, RS, LE, RE, LW, RW, LH, RH = range(8)          # order of the 8 joints
METRICS = [("elbow_flexion_peak_deg", "Peak elbow bend (deg)"),
           ("trunk_lean_peak_deg", "Peak trunk lean (deg)"),
           ("trunk_twist_peak_deg", "Peak trunk twist (deg)")]
# Validated categorical slots 1-3 (blue, orange, aqua) from the reference palette.
COLORS = ["#257de0", "#f47230", "#00b894"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def angle_between(a, b):
    cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def wrap180(deg):
    return (deg + 180.0) % 360.0 - 180.0


def analyze(seq, fps):
    rest = max(int(0.5 * fps), 3)
    elbow = {"left": angle_between(seq[:, LS] - seq[:, LE], seq[:, LW] - seq[:, LE]),
             "right": angle_between(seq[:, RS] - seq[:, RE], seq[:, RW] - seq[:, RE])}
    travel = {"left": np.linalg.norm(np.diff(seq[:, LW], axis=0), axis=1).sum(),
              "right": np.linalg.norm(np.diff(seq[:, RW], axis=0), axis=1).sum()}
    arm = max(travel, key=travel.get)
    e = elbow[arm]

    trunk = seq[:, [LS, RS]].mean(axis=1) - seq[:, [LH, RH]].mean(axis=1)
    lean = angle_between(trunk, np.tile(np.array([0.0, 1.0, 0.0]), (len(seq), 1)))
    lean_dev = lean - np.median(lean[:rest])

    sh, hp = seq[:, RS] - seq[:, LS], seq[:, RH] - seq[:, LH]
    twist = wrap180(np.degrees(np.arctan2(sh[:, 2], sh[:, 0]) - np.arctan2(hp[:, 2], hp[:, 0])))
    twist_dev = wrap180(twist - np.median(twist[:rest]))

    return {"active_arm": arm,
            "elbow_flexion_peak_deg": float(180.0 - e.min()),
            "elbow_range_deg": float(e.max() - e.min()),
            "trunk_lean_peak_deg": float(lean_dev.max()),
            "trunk_twist_peak_deg": float(np.abs(twist_dev).max()),
            "duration_sec": len(seq) / fps}


def load_set(folder, fps):
    rows = []
    for p in sorted(folder.glob("*.npz")):
        m = NAME_RE.match(p.stem)
        if not m:
            print(f"[skip] {p.name}: name must look like <class>_v<NN>")
            continue
        z = np.load(p)
        data, vfps = z["data"], float(z["fps"]) if "fps" in z.files else 30.0
        if data.size == 0:
            print(f"[skip] {p.stem}: no pose detected")
            continue
        n = int(data[:, 0].max()) + 1
        seq = fill_and_resample(to_sequence(data, n), vfps, fps)
        if seq is None or len(seq) < 10:
            print(f"[skip] {p.stem}: too few usable frames")
            continue
        rows.append({"video": p.stem, "class": m.group("cls"), **analyze(seq, fps)})
    return rows


def resolve(value):
    p = Path(value).expanduser()
    for c in ([p] if p.is_absolute() else [ROOT / p, Path.cwd() / p]):
        if c.is_dir():
            return c
    raise SystemExit(f"Folder not found: {value}")


def plot(by_video, sets, classes, path):
    fig, axes = plt.subplots(1, len(METRICS), figsize=(4.6 * len(METRICS), 4.4), sharex=True)
    offsets = np.linspace(-0.2, 0.2, len(sets)) if len(sets) > 1 else [0.0]
    rng = np.random.default_rng(0)
    for ax, (key, title) in zip(axes, METRICS):
        for si, label in enumerate(sets):
            for ci, cls in enumerate(classes):
                vals = np.array([r[key] for r in by_video if r["set"] == label and r["class"] == cls])
                if len(vals) == 0:
                    continue
                x = ci + offsets[si]
                ax.scatter(x + rng.uniform(-0.05, 0.05, len(vals)), vals, s=34,
                           color=COLORS[si], edgecolor="white", linewidth=1.0, zorder=3,
                           label=f"{label} (n per class = {len(vals)})" if ci == 0 else None)
                ax.hlines(vals.mean(), x - 0.09, x + 0.09, color=COLORS[si], linewidth=2, zorder=4)
                ax.annotate(f"{vals.mean():.0f}", (x + 0.1, vals.mean()), fontsize=8,
                            color=INK2, va="center", ha="left")
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_xticks(range(len(classes)))
        ax.set_xticklabels(classes, color=INK2)
        ax.set_xlim(-0.6, len(classes) - 0.4)
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bbbbbb")
        ax.tick_params(colors=INK2, length=0)
    axes[0].legend(frameon=False, fontsize=9, loc="upper left", labelcolor=INK)
    fig.suptitle("Movement size per video (dot = one video, bar = class mean)",
                 fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", action="append", required=True, metavar="LABEL=FOLDER",
                    help="A video set, e.g. train=data\\raw_keypoints (repeat, max 3).")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()
    if not 1 <= len(args.set) <= 3:
        raise SystemExit("Give 1 to 3 --set LABEL=FOLDER entries.")

    sets, by_video = [], []
    for item in args.set:
        if "=" not in item:
            raise SystemExit(f"--set must look like LABEL=FOLDER, got: {item}")
        label, folder = item.split("=", 1)
        rows = load_set(resolve(folder), args.fps)
        if not rows:
            raise SystemExit(f"No usable videos in {folder}")
        sets.append(label)
        by_video += [{"set": label, **r} for r in rows]
    classes = sorted({r["class"] for r in by_video})

    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "results" / "motion_analysis"
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["set", "video", "class", "active_arm", "duration_sec"] + [k for k, _ in METRICS] + \
           ["elbow_range_deg"]
    with open(out_dir / "motion_by_video.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in by_video:
            w.writerow({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in r.items()})

    summary = []
    print(f"{'set':<10}{'class':<10}{'n':>3}" + "".join(f"{k[:-4]:>26}" for k, _ in METRICS))
    for label in sets:
        for cls in classes:
            sel = [r for r in by_video if r["set"] == label and r["class"] == cls]
            if not sel:
                continue
            row = {"set": label, "class": cls, "n_videos": len(sel)}
            cells = []
            for k, _ in METRICS:
                v = np.array([r[k] for r in sel])
                sd = v.std(ddof=1) if len(v) > 1 else float("nan")
                row[f"{k}_mean"], row[f"{k}_sd"] = float(v.mean()), float(sd)
                cells.append(f"{v.mean():8.1f} +/- {sd:5.1f}".rjust(26))
            summary.append(row)
            print(f"{label:<10}{cls:<10}{len(sel):>3}" + "".join(cells))
    with open(out_dir / "motion_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows({k: (f"{v:.2f}" if isinstance(v, float) else v) for k, v in r.items()}
                    for r in summary)

    if len(sets) > 1:
        print(f"\nChange of class means, {sets[1]} minus {sets[0]} (degrees):")
        for cls in classes:
            a = [r for r in summary if r["set"] == sets[0] and r["class"] == cls]
            b = [r for r in summary if r["set"] == sets[1] and r["class"] == cls]
            if a and b:
                print(f"  {cls}: " + ", ".join(
                    f"{k[:-4]} {b[0][k + '_mean'] - a[0][k + '_mean']:+.1f}" for k, _ in METRICS))
    print("\nNote: with ~5 videos per class these are descriptive numbers, not statistics.")
    plot(by_video, sets, classes, out_dir / "motion_comparison.png")
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
