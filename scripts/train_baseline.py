"""Train the MLP on windowed 3D keypoints (baseline and later experiments).

Baseline (experiment 1):   py scripts\\train_baseline.py
Experiment 2 (more data):  py scripts\\train_baseline.py ^
        --dataset data\\dataset_subtle\\windows.npz --train-splits train extra_train ^
        --name exp2_subtle

Split labels in windows.npz:
    train / extra_train   used for training only if named in --train-splits
    val                   the ORIGINAL validation videos. The best epoch is chosen on its
                          loss, so every run is selected the same way and stays comparable.
    anything else         (e.g. extra_val, or extra_train for the baseline) is NEVER used
                          for training or epoch selection and is reported separately.

Writes results/<name>/ :
    history.csv            train/val loss and accuracy per epoch
    loss_curve.png         train/val loss + accuracy curves
    confusion_matrix.png / .csv   (rows = true class, columns = predicted)  [val]
    metrics.json           val loss/acc, per-class P/R/F1, most confused pair, config,
                           and "extra_eval": the same numbers for every other split
    val_predictions.csv    every validation window (use it to re-watch wrong clips)
    per_video_val.csv      accuracy per validation video
    eval_<split>_*.csv/png the same files for every other split
    model.pt               best weights + normalisation stats (for the demo script)

Keep the dataset and the split fixed for later experiments, change ONE thing,
and compare results/<name>/ folders (see compare_runs.py).
"""
import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent


class MLP(nn.Module):
    def __init__(self, in_dim, hidden, num_classes, dropout):
        super().__init__()
        layers, d = [], in_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.ReLU(), nn.Dropout(dropout)]
            d = h
        layers.append(nn.Linear(d, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def find_dataset(value):
    candidates = [Path(value).expanduser()] if value else [
        ROOT / "data" / "dataset" / "windows.npz",
        Path.cwd() / "data" / "dataset" / "windows.npz"]
    for c in candidates:
        options = [c] if c.is_absolute() else [Path.cwd() / c, ROOT / c]
        for o in options:
            if o.is_file():
                return o
    lines = "\n".join(f"  - {c}" for c in candidates)
    raise SystemExit("windows.npz not found. Run build_dataset.py first. Looked in:\n" + lines)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def per_class_metrics(cm):
    out = []
    for k in range(len(cm)):
        tp = cm[k, k]
        fp = cm[:, k].sum() - tp
        fn = cm[k, :].sum() - tp
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        out.append({"precision": float(p), "recall": float(r), "f1": float(f),
                    "support": int(cm[k].sum())})
    return out


def most_confused_pair(cm, names):
    best = None
    for i in range(len(cm)):
        for j in range(i + 1, len(cm)):
            total = int(cm[i, j] + cm[j, i])
            if total > 0 and (best is None or total > best["total_errors"]):
                best = {"class_a": names[i], "class_b": names[j],
                        f"{names[i]}_as_{names[j]}": int(cm[i, j]),
                        f"{names[j]}_as_{names[i]}": int(cm[j, i]),
                        "total_errors": total}
    return best


def plot_confusion(cm, names, path, title):
    n = len(names)
    fig, ax = plt.subplots(figsize=(1.6 * n + 2.5, 1.6 * n + 2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(n))
    ax.set_xticklabels(names, rotation=30, ha="right")
    ax.set_yticks(range(n))
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    thresh = cm.max() / 2 if cm.max() > 0 else 0
    for i in range(n):
        for j in range(n):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_history(history, best_epoch, path, title):
    ep = [h["epoch"] for h in history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(ep, [h["train_loss"] for h in history], label="train")
    axes[0].plot(ep, [h["val_loss"] for h in history], label="val")
    axes[0].set_title("Loss")
    axes[1].plot(ep, [h["train_acc"] for h in history], label="train")
    axes[1].plot(ep, [h["val_acc"] for h in history], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_ylim(0, 1.05)
    for ax in axes:
        ax.axvline(best_epoch, color="gray", linestyle="--", label=f"best epoch {best_epoch}")
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def evaluate_split(model, Xf, y, mask, video, win_start, fps, names, loss_fn, out_dir,
                   run_name, label, files):
    """Evaluate the (already loaded) model on one split and write its files."""
    n_cls = len(names)
    xs, ys = torch.from_numpy(Xf[mask]), torch.from_numpy(y[mask])
    with torch.no_grad():
        logits = model(xs)
        loss = float(loss_fn(logits, ys))
        probs = torch.softmax(logits, dim=1).numpy()
    pred = probs.argmax(1)
    yt = y[mask]
    cm = confusion(yt, pred, n_cls)
    pcm = per_class_metrics(cm)
    acc = float((pred == yt).mean())
    macro_f1 = float(np.mean([m["f1"] for m in pcm]))
    names_v, start_v = video[mask], win_start[mask]
    with open(out_dir / files["pred"], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "start_sec", "true", "pred", "confidence", "correct"])
        for i in range(len(yt)):
            w.writerow([names_v[i], f"{start_v[i] / fps:.2f}", names[yt[i]], names[pred[i]],
                        f"{probs[i].max():.3f}", int(pred[i] == yt[i])])
    per_video, video_correct = [], 0
    for v in sorted(set(names_v)):
        sel = names_v == v
        majority = int(np.bincount(pred[sel], minlength=n_cls).argmax())
        video_correct += int(majority == yt[sel][0])
        per_video.append([v, names[int(yt[sel][0])], int(sel.sum()),
                          f"{(pred[sel] == yt[sel]).mean():.3f}", names[majority]])
    with open(out_dir / files["per_video"], "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "true", "windows", "window_acc", "majority_pred"])
        w.writerows(per_video)
    np.savetxt(out_dir / files["cm_csv"], cm, fmt="%d", delimiter=",",
               header=",".join(names), comments="")
    plot_confusion(cm, names, out_dir / files["cm_png"],
                   f"{run_name} on {label}: acc {acc:.3f}")
    return {"loss": loss, "acc": acc, "macro_f1": macro_f1, "n_windows": int(mask.sum()),
            "n_videos": len(per_video), "video_acc": video_correct / len(per_video),
            "per_class": {names[k]: pcm[k] for k in range(n_cls)},
            "most_confused_pair": most_confused_pair(cm, names),
            "confusion": cm.tolist(), "per_video": per_video}


def print_eval(label, m, names):
    cm = np.array(m["confusion"])
    print(f"\n[{label}] {m['n_videos']} videos, {m['n_windows']} windows | "
          f"loss {m['loss']:.4f} | window acc {m['acc']:.3f} | "
          f"video acc {m['video_acc']:.3f} | macro F1 {m['macro_f1']:.3f}")
    print("  Confusion matrix (rows = true, cols = predicted):")
    print("              " + "".join(f"{n[:10]:>11}" for n in names))
    for k in range(len(names)):
        print(f"  {names[k][:11]:<12}" + "".join(f"{cm[k, j]:>11}" for j in range(len(names))))
    pair = m["most_confused_pair"]
    if pair:
        print(f"  Most confused pair: {pair['class_a']} <-> {pair['class_b']} "
              f"({pair['total_errors']} wrong windows)")
    else:
        print("  No confusion between classes.")
    print("  Per video:")
    for row in m["per_video"]:
        print(f"    {row[0]:<24} true={row[1]:<10} window acc={row[3]}  majority={row[4]}")


def elbow_angles(X, joint_names):
    """Elbow angle per frame in degrees (180 = arm fully straight, smaller = more bent).

    X: (windows, frames, joints, 3). The angle at the elbow is measured between the
    elbow->shoulder and elbow->wrist vectors, for the left and right arm.
    Returns (windows, frames * 2): per frame [left, right], frame after frame.
    """
    idx = {n: i for i, n in enumerate(joint_names)}
    out = []
    for side in ("left", "right"):
        sh, el, wr = (X[:, :, idx[f"{side}_{n}"], :] for n in ("shoulder", "elbow", "wrist"))
        a, b = sh - el, wr - el
        cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-8)
        out.append(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))
    return np.stack(out, axis=-1).reshape(len(X), -1).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default=None, help="Path to windows.npz")
    ap.add_argument("--name", default="baseline", help="Results folder name.")
    ap.add_argument("--out-dir", default=None, help="Default: <project>/results/<name>")
    ap.add_argument("--train-splits", nargs="+", default=["train"],
                    help="Split labels used for training (default: train).")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--hidden", type=int, nargs="+", default=[128, 64])
    ap.add_argument("--dropout", type=float, default=0.2)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--add-elbow-angle", action="store_true",
                    help="Experiment 3: append the left and right elbow angle (degrees, one value "
                         "per frame, computed from shoulder-elbow-wrist) to the 720 coordinates. "
                         "Nothing else changes (same split, model, settings).")
    args = ap.parse_args()

    ds_path = find_dataset(args.dataset)
    z = np.load(ds_path)
    X, y = z["X"], z["y"].astype(np.int64)
    split, video, win_start = z["split"], z["video"], z["win_start"]
    names = [str(c) for c in z["class_names"]]
    fps = float(z["fps"])
    n_cls = len(names)

    base = ds_path.parents[2] if len(ds_path.parents) > 2 else ds_path.parent
    out_dir = Path(args.out_dir) if args.out_dir else base / "results" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    present = sorted(set(str(s) for s in split))
    bad = [s for s in args.train_splits if s not in present]
    if bad:
        raise SystemExit(f"--train-splits {bad} not in the dataset (available: {present})")
    if "val" in args.train_splits:
        raise SystemExit("'val' is the validation split and cannot be a training split.")
    tr, va = np.isin(split, args.train_splits), split == "val"
    if tr.sum() == 0 or va.sum() == 0:
        raise SystemExit("Need both train and validation windows (check splits.json).")
    extra_labels = [s for s in present if s not in args.train_splits and s != "val"]

    Xf = X.reshape(len(X), -1).astype(np.float32)       # (N, window*joints*3)
    if args.add_elbow_angle:
        Xf = np.concatenate([Xf, elbow_angles(X, [str(j) for j in z["joint_names"]])], axis=1)
    mean = Xf[tr].mean(axis=0)                          # statistics from TRAIN only
    std = Xf[tr].std(axis=0) + 1e-6
    Xf = (Xf - mean) / std

    set_seed(args.seed)
    Xtr, ytr = torch.from_numpy(Xf[tr]), torch.from_numpy(y[tr])
    Xva, yva = torch.from_numpy(Xf[va]), torch.from_numpy(y[va])
    model = MLP(Xf.shape[1], args.hidden, n_cls, args.dropout)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=args.batch_size,
                        shuffle=True, generator=gen)

    n_tr_vid = len(set(video[tr]))
    print(f"input dim {Xf.shape[1]} | train splits {args.train_splits}: {n_tr_vid} videos, "
          f"{len(Xtr)} windows | val windows {len(Xva)} | classes {names} | params {n_params}")
    if extra_labels:
        print("Reported separately (never trained on): " + ", ".join(
            f"{s} ({len(set(video[split == s]))} videos)" for s in extra_labels))
    history, best = [], {"val_loss": float("inf"), "epoch": 0, "state": None}
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            o_tr, o_va = model(Xtr), model(Xva)
            h = {"epoch": epoch,
                 "train_loss": loss_fn(o_tr, ytr).item(), "val_loss": loss_fn(o_va, yva).item(),
                 "train_acc": (o_tr.argmax(1) == ytr).float().mean().item(),
                 "val_acc": (o_va.argmax(1) == yva).float().mean().item()}
        history.append(h)
        if h["val_loss"] < best["val_loss"]:
            best = {"val_loss": h["val_loss"], "epoch": epoch,
                    "state": {k: v.clone() for k, v in model.state_dict().items()}}
        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch {epoch:3d} | train loss {h['train_loss']:.4f} acc {h['train_acc']:.3f}"
                  f" | val loss {h['val_loss']:.4f} acc {h['val_acc']:.3f}")

    # ---- evaluate the best epoch (lowest ORIGINAL-validation loss) ----------------
    model.load_state_dict(best["state"])
    model.eval()
    best_h = history[best["epoch"] - 1]
    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    plot_history(history, best["epoch"], out_dir / "loss_curve.png",
                 f"{args.name}: val acc {best_h['val_acc']:.3f} (epoch {best['epoch']})")

    val = evaluate_split(model, Xf, y, va, video, win_start, fps, names, loss_fn, out_dir,
                         args.name, "val",
                         {"pred": "val_predictions.csv", "per_video": "per_video_val.csv",
                          "cm_csv": "confusion_matrix.csv", "cm_png": "confusion_matrix.png"})
    extra_eval = {}
    for s in extra_labels:
        extra_eval[s] = evaluate_split(
            model, Xf, y, split == s, video, win_start, fps, names, loss_fn, out_dir,
            args.name, s,
            {"pred": f"eval_{s}_predictions.csv", "per_video": f"eval_{s}_per_video.csv",
             "cm_csv": f"eval_{s}_confusion_matrix.csv", "cm_png": f"eval_{s}_confusion_matrix.png"})

    metrics = {
        "name": args.name, "best_epoch": best["epoch"],
        "val_loss": val["loss"], "val_acc": val["acc"],
        "train_loss": best_h["train_loss"], "train_acc": best_h["train_acc"],
        "macro_f1": val["macro_f1"], "val_video_acc": val["video_acc"], "n_params": n_params,
        "n_train_windows": int(tr.sum()), "n_train_videos": n_tr_vid,
        "n_val_windows": int(va.sum()),
        "per_class": val["per_class"],
        "most_confused_pair": val["most_confused_pair"],
        "extra_eval": {s: {k: v for k, v in m.items() if k != "per_video"}
                       for s, m in extra_eval.items()},
        "config": {**vars(args), "input_dim": int(Xf.shape[1]),
                   "window": int(z["window"]), "stride": int(z["stride"]), "fps": fps,
                   "dataset_file": str(ds_path)},
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False),
                                          encoding="utf-8")
    torch.save({"state_dict": best["state"], "mean": torch.from_numpy(mean),
                "std": torch.from_numpy(std), "class_names": names,
                "hidden": list(args.hidden), "dropout": args.dropout,
                "window": int(z["window"]), "fps": fps,
                "joint_index": [int(j) for j in z["joint_index"]]}, out_dir / "model.pt")

    print(f"\nBest epoch {best['epoch']} (lowest val loss)")
    print_eval("val = original validation videos", val, names)
    for s, m in extra_eval.items():
        print_eval(s, m, names)
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
