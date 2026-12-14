"""Copy only what belongs in the GitHub repo into one clean folder (no videos).

Run from the project root:   py scripts\\prepare_repo.py
Result: <project root>\\repo_upload   -> upload this folder's contents to GitHub.
Keep README.md, requirements.txt and .gitignore in the project root before running.
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".wmv", ".webm", ".mpg", ".mpeg"}
SKIP_NAMES = {"windows.npz", "__pycache__"}


def copy_file(src, dst, copied):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    copied.append(dst)


def copy_tree(src_dir, dst_dir, copied, skipped):
    for p in sorted(src_dir.rglob("*")):
        if not p.is_file():
            continue
        if src_dir.name.startswith("raw_keypoints") and not p.name.startswith("class") \
                and p.name != "demo_full.npz" and not p.name.startswith("demo_full"):
            skipped.append(p)                # only our class*/demo keypoints
            continue
        if any(part in SKIP_NAMES for part in p.parts) or p.name in SKIP_NAMES \
                or p.suffix.lower() in VIDEO_EXT or p.suffix == ".pyc":
            skipped.append(p)
            continue
        copy_file(p, dst_dir / p.relative_to(src_dir), copied)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "repo_upload"))
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    copied, skipped, missing = [], [], []

    for name in ("README.md", "requirements.txt", ".gitignore"):
        src = ROOT / name
        if src.exists():
            copy_file(src, out / name, copied)
        else:
            missing.append(name)

    if (ROOT / "scripts").is_dir():
        copy_tree(ROOT / "scripts", out / "scripts", copied, skipped)
    else:
        missing.append("scripts/")

    data = ROOT / "data"
    if data.is_dir():
        for d in sorted(data.iterdir()):
            if d.is_dir() and d.name.startswith("previews"):
                skipped.append(d)            # preview videos
            elif d.is_dir() and (d.name.startswith("raw_keypoints") or d.name.startswith("dataset")):
                copy_tree(d, out / "data" / d.name, copied, skipped)
            else:
                skipped.append(d)            # other course material (MNIST, hw_results, ...)
    else:
        missing.append("data/")

    labels = ROOT / "demo" / "demo_labels.csv"
    if labels.exists():
        copy_file(labels, out / "demo" / "demo_labels.csv", copied)
    else:
        missing.append("demo/demo_labels.csv")

    if (ROOT / "results").is_dir():
        copy_tree(ROOT / "results", out / "results", copied, skipped)
    else:
        missing.append("results/")

    total = sum(p.stat().st_size for p in copied) / 1e6
    print(f"Copied {len(copied)} files ({total:.1f} MB) to {out}")
    print(f"Left out {len(skipped)} items (videos, previews, windows.npz)")
    n_npz = len(list((out / "data").rglob("*.npz"))) if (out / "data").exists() else 0
    n_pt = len(list((out / "results").rglob("model.pt"))) if (out / "results").exists() else 0
    print(f"keypoint/dataset npz: {n_npz} | model.pt: {n_pt}")
    big = [p for p in copied if p.stat().st_size > 50e6]
    for p in big:
        print(f"[warn] over 50 MB, GitHub web upload may refuse: {p}")
    for m in missing:
        print(f"[missing] {m}")
    leftovers = [p for p in out.rglob("*") if p.suffix.lower() in VIDEO_EXT]
    print("Videos in upload folder:", len(leftovers), "(must be 0)")


if __name__ == "__main__":
    main()
