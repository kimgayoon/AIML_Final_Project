"""Run the COURSE-PROVIDED baseline MLP (p3_train_mlp.py) on our data, for the comparison
the guide asks for ("compare your final model with the provided baseline MLP").

What is copied from the provided p3_train_mlp.py (unchanged):
    ActionMLP: Flatten -> Linear(30*99,128) -> ReLU -> Linear(128,64) -> ReLU -> Linear(64,3)
    Adam, lr 0.001, batch 16, 30 epochs, CrossEntropyLoss, torch.manual_seed(42),
    no normalisation, no dropout, best epoch = highest validation accuracy.
What is ours: the data (windows.npz built with --all-joints, i.e. all 33 landmarks x 30
frames) and the evaluation (same video split, same confusion matrices, extra splits).

Usage (after build_dataset.py --all-joints, see README):
    py scripts\\train_provided_mlp.py --dataset data\\dataset_subtle_all33\\windows.npz ^
        --train-splits train --name provided_s42 --seed 42
Add --train-splits train extra_train to give it the same extra videos as experiment 2.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from train_baseline import confusion, per_class_metrics, most_confused_pair, plot_confusion

ROOT = Path(__file__).resolve().parent.parent
BATCH_SIZE, EPOCHS, LEARNING_RATE = 16, 30, 0.001      # values from p3_train_mlp.py


class ActionMLP(nn.Module):                            # copied from p3_train_mlp.py
    def __init__(self, input_size=30 * 99, num_classes=2):
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_size, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        return self.network(x)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", default="data/dataset_subtle_all33/windows.npz")
    ap.add_argument("--train-splits", nargs="+", default=["train"])
    ap.add_argument("--name", default="provided_s42")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ds = Path(args.dataset)
    ds = ds if ds.is_absolute() else (ROOT / ds if (ROOT / ds).exists() else Path.cwd() / ds)
    z = np.load(ds)
    X, y = z["X"], z["y"].astype(np.int64)
    split, video, win_start = z["split"], z["video"], z["win_start"]
    names = [str(c) for c in z["class_names"]]
    if X.shape[2] != 33:
        raise SystemExit(f"Expected 33 landmarks, got {X.shape[2]}. Build with --all-joints.")
    Xf = X.reshape(len(X), -1).astype(np.float32)          # (N, 30*99), no normalisation
    tr, va = np.isin(split, args.train_splits), split == "val"
    out_dir = ROOT / "results" / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.seed)
    Xtr, ytr = torch.from_numpy(Xf[tr]), torch.from_numpy(y[tr])
    Xva, yva = torch.from_numpy(Xf[va]), torch.from_numpy(y[va])
    loader = DataLoader(TensorDataset(Xtr, ytr), batch_size=BATCH_SIZE, shuffle=True)
    model = ActionMLP(num_classes=len(names))
    loss_fn = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    print(f"{args.name}: input {Xf.shape[1]} | train {args.train_splits}: "
          f"{len(set(video[tr]))} videos, {len(Xtr)} windows | val {len(Xva)} windows | "
          f"params {sum(p.numel() for p in model.parameters())}")

    best_acc, best_state, best_epoch, hist = -1.0, None, 0, []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            o_tr, o_va = model(Xtr), model(Xva)
            h = {"epoch": epoch, "train_loss": loss_fn(o_tr, ytr).item(),
                 "val_loss": loss_fn(o_va, yva).item(),
                 "train_acc": (o_tr.argmax(1) == ytr).float().mean().item(),
                 "val_acc": (o_va.argmax(1) == yva).float().mean().item()}
        hist.append(h)
        if h["val_acc"] > best_acc:                          # same rule as p3_train_mlp.py
            best_acc, best_epoch = h["val_acc"], epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    print(f"best epoch {best_epoch} (val acc {best_acc:.3f})")

    result = {"config": {"batch_size": BATCH_SIZE, "epochs": EPOCHS, "lr": LEARNING_RATE,
                         "seed": args.seed, "train_splits": args.train_splits,
                         "selection": "highest validation accuracy (as in p3_train_mlp.py)"},
              "best_epoch": best_epoch, "splits": {}}
    for s in ["val"] + [s for s in sorted(set(map(str, split))) if s not in ("val",)]:
        m = split == s
        if m.sum() == 0:
            continue
        with torch.no_grad():
            logits = model(torch.from_numpy(Xf[m]))
            loss = loss_fn(logits, torch.from_numpy(y[m])).item()
        pred = logits.argmax(1).numpy()
        cm = confusion(y[m], pred, len(names))
        pc = per_class_metrics(cm)
        acc = float((pred == y[m]).mean())
        trained = s in args.train_splits
        vids = {}
        for v in sorted(set(video[m])):
            mv = video[m] == v
            vids[str(v)] = float((pred[mv] == y[m][mv]).mean())
        result["splits"][s] = {"acc": acc, "loss": loss, "n_windows": int(m.sum()),
                               "used_for_training": trained,
                               "macro_f1": float(np.mean([c["f1"] for c in pc])),
                               "per_class": pc, "confusion": cm.tolist(),
                               "most_confused_pair": most_confused_pair(cm, names),
                               "per_video_acc": vids}
        plot_confusion(cm, names, out_dir / f"{s}_confusion_matrix.png",
                       f"{args.name} [{s}] acc {acc:.3f}")
        np.savetxt(out_dir / f"{s}_confusion_matrix.csv", cm, fmt="%d", delimiter=",")
        tag = " (trained on)" if trained else ""
        print(f"  {s:<12}{tag:<14} acc {acc:.3f}  recall " +
              "  ".join(f"{names[k]} {pc[k]['recall']:.2f}" for k in range(len(names))))
    with open(out_dir / "history.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(hist[0]))
        w.writeheader()
        w.writerows(hist)
    (out_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    torch.save({"state_dict": model.state_dict(), "class_names": names}, out_dir / "model.pt")
    print(f"Saved to {out_dir}")


if __name__ == "__main__":
    main()
