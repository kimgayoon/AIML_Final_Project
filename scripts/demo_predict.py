"""Run the trained model on a demo video and draw the prediction on the video.

Step 1 (extract keypoints of the demo video into their OWN folder, never into training data):
    py scripts\\p1_create_raw_keypoints.py --input-dir demo ^
        --out-dir data\\raw_keypoints_demo --preview-dir data\\previews_demo
Step 2 (predict + draw):
    py scripts\\demo_predict.py --model results\\exp2_s42\\model.pt --video demo\\demo_full.mp4

Optional: --labels demo\\demo_labels.csv  (start_sec,end_sec,class) adds a ground-truth strip,
accuracy and a confusion matrix. Without it the script only shows predictions.

The model has no "rest" class, so while the arm is still it would still pick one of the three
classes. A simple rule marks such windows as "still" (wrist height moves less than --rest-range
metres inside the 1 s window). This is a display heuristic, not part of the trained model;
use --no-rest to switch it off.

Writes results/demo/: demo_pred.mp4, demo_timeline.csv, demo_timeline.png, demo_segments.csv,
and (with --labels) demo_confusion.png/.csv, demo_metrics.json.
Overlay text is English only (OpenCV cannot draw Korean).
"""
import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from build_dataset import fill_and_resample, make_windows, to_sequence
from train_baseline import MLP, confusion

ROOT = Path(__file__).resolve().parent.parent
# BGR colours for OpenCV; hex for matplotlib (same order: class00, class01, class02)
BGR = [(224, 125, 37), (48, 114, 244), (148, 184, 0)]
HEX = ["#257de0", "#f47230", "#00b894"]
REST_BGR, REST_HEX = (170, 170, 170), "#aaaaaa"
RW, LW = 5, 4          # index of right / left wrist among the 8 joints


def resolve(value):
    p = Path(value).expanduser()
    if p.is_absolute():
        return p
    for base in (ROOT, Path.cwd()):
        if (base / p).exists():
            return base / p
    return ROOT / p


def read_labels(path, names):
    rows = []
    with open(path, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            c = r["class"].strip()
            if c not in names:
                raise SystemExit(f"Unknown class in {path.name}: {c} (model knows {names})")
            rows.append((float(r["start_sec"]), float(r["end_sec"]), names.index(c)))
    return rows


def label_at(rows, t):
    for s, e, c in rows:
        if s <= t < e:
            return c
    return -1


def put(img, text, org, scale=0.8, color=(255, 255, 255), thick=2):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def segments(frame_pred, fps, min_sec):
    out, start = [], 0
    for i in range(1, len(frame_pred) + 1):
        if i == len(frame_pred) or frame_pred[i] != frame_pred[start]:
            if (i - start) / fps >= min_sec:
                out.append((start / fps, i / fps, int(frame_pred[start])))
            start = i
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="results/<run>/model.pt (e.g. exp2_s42)")
    ap.add_argument("--video", required=True, help="demo video, e.g. demo\\demo_full.mp4")
    ap.add_argument("--keypoints", default=None,
                    help="npz from p1_create_raw_keypoints (default data\\raw_keypoints_demo\\<video>.npz)")
    ap.add_argument("--labels", default=None, help="optional demo_labels.csv")
    ap.add_argument("--stride", type=int, default=1, help="window step in frames (1 = smoothest)")
    ap.add_argument("--rest-range", type=float, default=0.12,
                    help="wrist height range (m) in a window below which it counts as 'still'")
    ap.add_argument("--no-rest", action="store_true")
    ap.add_argument("--min-segment", type=float, default=0.5, help="shortest segment listed (s)")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    model_path, video_path = resolve(args.model), resolve(args.video)
    if not model_path.is_file():
        raise SystemExit(f"Model not found: {model_path}")
    if not video_path.is_file():
        raise SystemExit(f"Video not found: {video_path}")
    kp_path = resolve(args.keypoints) if args.keypoints else \
        resolve(f"data/raw_keypoints_demo/{video_path.stem}.npz")
    if not kp_path.is_file():
        raise SystemExit(f"Keypoints not found: {kp_path}\nRun p1_create_raw_keypoints.py on the "
                         f"demo folder first (see the top of this file).")
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "results" / "demo"
    out_dir.mkdir(parents=True, exist_ok=True)

    ck = torch.load(model_path, map_location="cpu", weights_only=True)
    names, window, fps = list(ck["class_names"]), int(ck["window"]), float(ck["fps"])
    mean, std = ck["mean"].numpy(), ck["std"].numpy()
    model = MLP(len(mean), ck["hidden"], len(names), ck["dropout"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    n_cls = len(names)

    z = np.load(kp_path)
    data, vfps_kp = z["data"], float(z["fps"]) if "fps" in z.files else 30.0
    if data.size == 0:
        raise SystemExit("No pose detected in the demo video.")
    n_frames = int(data[:, 0].max()) + 1
    checks = kp_path.with_name(kp_path.stem + "_checks.csv")
    if checks.exists():
        with open(checks, newline="", encoding="utf-8") as f:
            n_frames = max(n_frames, sum(1 for _ in csv.DictReader(f)))
    seq = fill_and_resample(to_sequence(data, n_frames), vfps_kp, fps)
    if seq is None:
        raise SystemExit("Too few usable pose frames in the demo video.")
    win, starts = make_windows(seq, window, args.stride)
    if len(win) == 0:
        raise SystemExit("Demo video is shorter than one window.")

    xf = (win.reshape(len(win), -1).astype(np.float32) - mean) / std
    with torch.no_grad():
        wprobs = torch.softmax(model(torch.from_numpy(xf)), dim=1).numpy()
    still_win = np.zeros(len(win), dtype=bool)
    if not args.no_rest:
        for i, s in enumerate(starts):
            y = seq[s:s + window][:, [LW, RW], 1]          # wrist heights (y is up)
            still_win[i] = (y.max(axis=0) - y.min(axis=0)).max() < args.rest_range

    # Per-frame probabilities: average of every window that covers the frame.
    T = len(seq)
    acc, cnt, rest_cnt = np.zeros((T, n_cls)), np.zeros(T), np.zeros(T)
    for i, s in enumerate(starts):
        acc[s:s + window] += wprobs[i]
        cnt[s:s + window] += 1
        rest_cnt[s:s + window] += still_win[i]
    covered = cnt > 0
    probs = np.zeros((T, n_cls))
    probs[covered] = acc[covered] / cnt[covered, None]
    still = np.zeros(T, dtype=bool)
    still[covered] = rest_cnt[covered] / cnt[covered] > 0.5
    pred = probs.argmax(1)
    conf = probs.max(1)
    pred_show = np.where(still, -2, pred)                  # -2 = still, -1 = not covered
    pred_show[~covered] = -1

    labels = read_labels(resolve(args.labels), names) if args.labels else None
    times = np.arange(T) / fps
    truth = np.array([label_at(labels, t) for t in times]) if labels else None

    # ---- timeline csv -------------------------------------------------------
    with open(out_dir / "demo_timeline.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["time_sec", "pred", "confidence", "still"] + (["truth"] if labels else []))
        for i in range(T):
            p = "none" if pred_show[i] == -1 else ("still" if pred_show[i] == -2 else names[pred[i]])
            row = [f"{times[i]:.2f}", p, f"{conf[i]:.3f}", int(still[i])]
            if labels:
                row.append(names[truth[i]] if truth[i] >= 0 else "")
            w.writerow(row)
    segs = segments(pred_show, fps, args.min_segment)
    with open(out_dir / "demo_segments.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["start_sec", "end_sec", "pred", "mean_confidence"])
        for s, e, c in segs:
            a, b = int(round(s * fps)), int(round(e * fps))
            lab = "none" if c == -1 else ("still" if c == -2 else names[c])
            w.writerow([f"{s:.2f}", f"{e:.2f}", lab, f"{conf[a:b].mean():.3f}"])

    # ---- timeline figure ----------------------------------------------------
    rows = 3 if labels else 2
    fig, axes = plt.subplots(rows, 1, figsize=(12, 1.2 + 1.1 * rows), sharex=True,
                             gridspec_kw={"height_ratios": [1] * (rows - 1) + [1.6]})
    def strip(ax, arr, title):
        for s, e, c in segments(arr, fps, 0):
            col = REST_HEX if c == -2 else (HEX[c] if c >= 0 else "#ffffff")
            ax.axvspan(s, e, color=col, lw=0)
        ax.set_yticks([]); ax.set_ylabel(title, rotation=0, ha="right", va="center", fontsize=10)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
    strip(axes[0], pred_show, "Predicted")
    if labels:
        strip(axes[1], truth, "Ground truth")
    axc = axes[-1]
    axc.plot(times, conf, color="#444444", linewidth=1.4)
    axc.set_ylim(0, 1.02); axc.set_ylabel("Confidence", fontsize=10)
    axc.set_xlabel("Time (s)")
    for side in ("top", "right"):
        axc.spines[side].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=HEX[k]) for k in range(n_cls)]
    handles.append(plt.Rectangle((0, 0), 1, 1, color=REST_HEX))
    axes[0].legend(handles, names + ["still (not classified)"], ncol=n_cls + 1, frameon=False,
                   fontsize=9, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(out_dir / "demo_timeline.png", dpi=150, facecolor="white")
    plt.close(fig)

    # ---- metrics when labels exist -----------------------------------------
    metrics = {}
    if labels:
        sel = (truth >= 0) & (pred_show >= 0)               # labelled + not "still"
        sel_all = truth >= 0
        cm = confusion(truth[sel], pred[sel], n_cls)
        acc_active = float((truth[sel] == pred[sel]).mean()) if sel.any() else float("nan")
        acc_forced = float((truth[sel_all] == pred[sel_all]).mean())
        np.savetxt(out_dir / "demo_confusion.csv", cm, fmt="%d", delimiter=",",
                   header=",".join(names), comments="")
        fig, ax = plt.subplots(figsize=(4.6, 4.2))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(n_cls)); ax.set_xticklabels(names, fontsize=9)
        ax.set_yticks(range(n_cls)); ax.set_yticklabels(names, fontsize=9)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        for i in range(n_cls):
            for j in range(n_cls):
                ax.text(j, i, cm[i, j], ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "#222222", fontsize=13)
        ax.set_title(f"Demo: frame accuracy {acc_active:.3f}", fontsize=11)
        fig.tight_layout(); fig.savefig(out_dir / "demo_confusion.png", dpi=150, facecolor="white")
        plt.close(fig)
        metrics = {"frames_labelled": int(sel_all.sum()), "frames_scored": int(sel.sum()),
                   "frame_acc_excluding_still": acc_active,
                   "frame_acc_if_still_forced_to_a_class": acc_forced,
                   "confusion": cm.tolist(), "classes": names}
        (out_dir / "demo_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # ---- overlay video -------------------------------------------------------
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video_path}")
    vfps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = out_dir / "demo_pred.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), vfps, (W, H))
    if not writer.isOpened():
        cap.release()
        raise SystemExit(f"Cannot write video: {out_path}")
    total_t = T / fps
    strip_h = max(14, H // 40)
    sc = min(max(W / 1280.0, 0.4), 1.6)               # text size follows the video width
    bh = int(56 * sc) + 8
    th = max(1, int(round(2 * sc)))
    try:
        f_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = f_idx / vfps
            i = min(int(round(t * fps)), T - 1)
            show = pred_show[i]
            if show == -1:
                text, col = "no prediction yet", REST_BGR
            elif show == -2:
                text, col = "still (not classified)", REST_BGR
            else:
                text, col = f"{names[pred[i]]}   conf {conf[i]:.2f}", BGR[pred[i]]
            cv2.rectangle(frame, (0, 0), (W, bh), (0, 0, 0), -1)
            cv2.rectangle(frame, (0, 0), (int(14 * sc) + 2, bh), col, -1)
            put(frame, f"Pred: {text}", (int(26 * sc) + 4, int(bh * 0.68)), 0.95 * sc,
                col if show >= 0 else (230, 230, 230), th)
            if labels:
                gt = truth[i]
                wrong = gt >= 0 and show >= 0 and gt != pred[i]
                gt_text = names[gt] if gt >= 0 else "(no label)"
                put(frame, f"GT: {gt_text}", (W - int(300 * sc) - 10, int(bh * 0.68)), 0.8 * sc,
                    (80, 80, 255) if wrong else (230, 230, 230), th)
                if wrong:
                    cv2.rectangle(frame, (0, 0), (W - 1, H - 1), (0, 0, 255), 6)
            # bottom timeline: predicted strip, optional truth strip, cursor
            y0 = H - strip_h * (2 if labels else 1) - 6
            for k, (arr, off) in enumerate([(pred_show, 0)] + ([(truth, 1)] if labels else [])):
                for s, e, c in segments(arr, fps, 0):
                    c_bgr = REST_BGR if c == -2 else (BGR[c] if c >= 0 else (40, 40, 40))
                    x1, x2 = int(s / total_t * W), max(int(e / total_t * W), int(s / total_t * W) + 1)
                    cv2.rectangle(frame, (x1, y0 + off * strip_h), (x2, y0 + (off + 1) * strip_h - 1),
                                  c_bgr, -1)
            cx = int(min(t / total_t, 1.0) * W)
            cv2.line(frame, (cx, y0 - 6), (cx, H - 2), (255, 255, 255), 2)
            writer.write(frame)
            f_idx += 1
    finally:
        cap.release()
        writer.release()

    # ---- console summary -------------------------------------------------------
    print(f"Video {video_path.name}: {T / fps:.1f} s, {len(win)} windows (stride {args.stride})")
    share = {("still" if c == -2 else names[c]): float((pred_show == c).mean())
             for c in [-2] + list(range(n_cls))}
    print("Share of time: " + ", ".join(f"{k} {v:.0%}" for k, v in share.items()))
    print("Predicted segments (>= %.1f s):" % args.min_segment)
    for s, e, c in segs:
        a, b = int(round(s * fps)), int(round(e * fps))
        lab = "none" if c == -1 else ("still" if c == -2 else names[c])
        print(f"  {s:6.1f} - {e:6.1f} s  {lab:<8} conf {conf[a:b].mean():.2f}")
    if labels:
        print(f"Frame accuracy on labelled, non-still frames: {metrics['frame_acc_excluding_still']:.3f} "
              f"({metrics['frames_scored']} frames); counting 'still' as wrong-forced: "
              f"{metrics['frame_acc_if_still_forced_to_a_class']:.3f}")
    print(f"Saved to {out_dir}  (open demo_pred.mp4)")


if __name__ == "__main__":
    main()
