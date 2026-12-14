"""Evaluate a trained model on a separate video set (never used for training).

Example (subtle-movement videos, keypoints already extracted):
    py scripts\\evaluate_model.py --model results\\baseline\\model.pt ^
        --raw-dir data\\raw_keypoints_subtle --name subtle_eval ^
        --compare results\\baseline\\metrics.json

Video names must be <class>_v<NN>, e.g. class00_v01 (class must exist in the model).
Writes results/<name>/: predictions.csv, per_video.csv, confusion_matrix.png/.csv,
metrics.json. Uses the same window/fps/joints/normalisation as the training run.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from build_dataset import NAME_RE, fill_and_resample, make_windows, to_sequence
from train_baseline import (MLP, confusion, most_confused_pair, per_class_metrics,
                            plot_confusion)

ROOT = Path(__file__).resolve().parent.parent


def resolve(value):
    p = Path(value).expanduser()
    if p.is_absolute():
        return p
    for base in (ROOT, Path.cwd()):
        if (base / p).exists():
            return base / p
    return ROOT / p


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="results/<run>/model.pt")
    ap.add_argument("--raw-dir", required=True, help="Folder with the .npz keypoints to test.")
    ap.add_argument("--name", required=True, help="Output folder name under results/.")
    ap.add_argument("--stride", type=int, default=5)
    ap.add_argument("--compare", default=None, help="metrics.json of the training run.")
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    model_path, raw_dir = resolve(args.model), resolve(args.raw_dir)
    if not model_path.is_file():
        raise SystemExit(f"Model not found: {model_path}")
    files = sorted(raw_dir.glob("*.npz")) if raw_dir.is_dir() else []
    if not files:
        raise SystemExit(f"No .npz files in {raw_dir}")

    ck = torch.load(model_path, map_location="cpu", weights_only=True)
    names, window, fps = list(ck["class_names"]), int(ck["window"]), float(ck["fps"])
    mean, std = ck["mean"].numpy(), ck["std"].numpy()
    model = MLP(len(mean), ck["hidden"], len(names), ck["dropout"])
    model.load_state_dict(ck["state_dict"])
    model.eval()

    X, y, vid, starts = [], [], [], []
    for p in files:
        m = NAME_RE.match(p.stem)
        if not m or m.group("cls") not in names:
            print(f"[skip] {p.name}: need <class>_v<NN> with a class the model knows {names}")
            continue
        z = np.load(p)
        data, vfps = z["data"], float(z["fps"]) if "fps" in z.files else 30.0
        if data.size == 0:
            print(f"[skip] {p.stem}: no pose detected")
            continue
        n_frames = int(data[:, 0].max()) + 1
        checks = p.with_name(p.stem + "_checks.csv")
        if checks.exists():
            with open(checks, newline="", encoding="utf-8") as f:
                n_frames = max(n_frames, sum(1 for _ in csv.DictReader(f)))
        seq = fill_and_resample(to_sequence(data, n_frames), vfps, fps)
        if seq is None:
            print(f"[skip] {p.stem}: too few usable frames")
            continue
        win, st = make_windows(seq, window, args.stride)
        if len(win) == 0:
            print(f"[skip] {p.stem}: shorter than one window")
            continue
        X.append(win)
        y += [names.index(m.group("cls"))] * len(win)
        vid += [p.stem] * len(win)
        starts += list(st)
    if not X:
        raise SystemExit("Nothing to evaluate.")

    X = np.concatenate(X)
    y, vid, starts = np.array(y), np.array(vid), np.array(starts)
    xf = (X.reshape(len(X), -1).astype(np.float32) - mean) / std
    with torch.no_grad():
        probs = torch.softmax(model(torch.from_numpy(xf)), dim=1).numpy()
    pred = probs.argmax(1)

    n = len(names)
    cm = confusion(y, pred, n)
    pcm = per_class_metrics(cm)
    acc = float((pred == y).mean())
    macro_f1 = float(np.mean([m["f1"] for m in pcm]))
    pair = most_confused_pair(cm, names)

    out_dir = Path(args.out_dir) if args.out_dir else raw_dir.parent.parent / "results" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "start_sec", "true", "pred", "confidence", "correct"])
        for i in range(len(y)):
            w.writerow([vid[i], f"{starts[i] / fps:.2f}", names[y[i]], names[pred[i]],
                        f"{probs[i].max():.3f}", int(pred[i] == y[i])])
    per_video, video_correct = [], 0
    for v in sorted(set(vid)):
        sel = vid == v
        majority = int(np.bincount(pred[sel], minlength=n).argmax())
        video_correct += int(majority == y[sel][0])
        per_video.append([v, names[int(y[sel][0])], int(sel.sum()),
                          f"{(pred[sel] == y[sel]).mean():.3f}",
                          f"{probs[sel].max(axis=1).mean():.3f}", names[majority]])
    with open(out_dir / "per_video.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "true", "windows", "window_acc", "mean_confidence", "majority_pred"])
        w.writerows(per_video)
    np.savetxt(out_dir / "confusion_matrix.csv", cm, fmt="%d", delimiter=",",
               header=",".join(names), comments="")
    title = f"{args.name}: window acc {acc:.3f}"
    plot_confusion(cm, names, out_dir / "confusion_matrix.png", title)
    metrics = {"name": args.name, "model": str(model_path), "n_videos": len(per_video),
               "n_windows": int(len(y)), "window_acc": acc,
               "video_acc_majority": video_correct / len(per_video), "macro_f1": macro_f1,
               "per_class": {names[k]: pcm[k] for k in range(n)}, "most_confused_pair": pair}
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                          encoding="utf-8")

    print(f"{len(per_video)} videos, {len(y)} windows")
    print(f"Window accuracy {acc:.3f} | video accuracy (majority) "
          f"{video_correct}/{len(per_video)} | macro F1 {macro_f1:.3f}")
    print("Confusion matrix (rows = true, cols = predicted):")
    print("            " + "".join(f"{c[:10]:>11}" for c in names))
    for k in range(n):
        print(f"{names[k][:11]:<12}" + "".join(f"{cm[k, j]:>11}" for j in range(n)))
    if pair:
        print(f"Most confused pair: {pair['class_a']} <-> {pair['class_b']} "
              f"({pair['total_errors']} wrong windows)")
    print("Per video:")
    for r in per_video:
        print(f"  {r[0]:<16} true={r[1]:<10} window acc={r[3]} conf={r[4]} majority={r[5]}")
    if args.compare:
        base = json.loads(resolve(args.compare).read_text(encoding="utf-8"))
        print(f"\nCompared with {base['name']} (its own validation set):")
        print(f"  accuracy  {base['val_acc']:.3f} -> {acc:.3f}")
        print(f"  macro F1  {base['macro_f1']:.3f} -> {macro_f1:.3f}")
        for c in names:
            if c in base["per_class"]:
                print(f"  recall {c:<10} {base['per_class'][c]['recall']:.3f} -> "
                      f"{metrics['per_class'][c]['recall']:.3f}")
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
