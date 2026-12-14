"""Build a windowed dataset (split by VIDEO) from the raw keypoint files.

Experiment 1 (baseline dataset):
    py scripts\\build_dataset.py
    Input : data/raw_keypoints/<class>_v<NN>.npz   e.g. class00_v01.npz
            (made by p1_create_raw_keypoints.py; 'data' columns:
             frame, landmark, x, y, z, visibility)
    Output: data/dataset/windows.npz      X, y, video, split, win_start, ...
            data/dataset/splits.json      which video is train / val (kept fixed)
            data/dataset/video_report.csv per-video quality report

Experiment 2 (add less-precise-movement videos, original split untouched):
    py scripts\\build_dataset.py --extra-dir data\\raw_keypoints_subtle
    Output: data/dataset_subtle/windows.npz  (+ splits.json, video_report.csv)
    split labels:  train, val           = the ORIGINAL videos, exactly as in splits.json
                   extra_train          = extra videos that may be used for training
                   extra_val            = extra videos held out for evaluation only
    train_baseline.py --train-splits train           -> baseline (extra videos unseen)
    train_baseline.py --train-splits train extra_train -> experiment 2

Each step solves one problem (use this list in the report):
  1. keep 8 upper-body joints        -> the task only needs shoulders/elbows/wrists/hips
  2. interpolate frames with no pose -> no NaN / gaps in the model input
  3. resample every video to one fps -> a window always covers the same time span
  4. cut fixed-length windows        -> many samples from one short video
  5. split by video, never by window -> windows of one video are near duplicates,
                                        so a window split would leak into validation
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
JOINT_NAMES = ["left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
               "left_wrist", "right_wrist", "left_hip", "right_hip"]
JOINT_INDEX = [11, 12, 13, 14, 15, 16, 23, 24]   # MediaPipe pose landmark ids
NAME_RE = re.compile(r"^(?P<cls>.+)_v(?P<idx>\d+)$")  # class00_v01


def resolve_dir(value, must_have_npz=True):
    """Find a folder given relative to the project root or the current folder."""
    p = Path(value).expanduser()
    for c in ([p] if p.is_absolute() else [ROOT / p, Path.cwd() / p]):
        if c.is_dir() and (not must_have_npz or any(c.glob("*.npz"))):
            return c
    return None


def find_raw_dir(value):
    if value:
        found = resolve_dir(value)
        if found:
            return found
        raise SystemExit(f"No .npz files found in: {value}")
    found = resolve_dir("data/raw_keypoints")
    if found:
        return found
    raise SystemExit("No .npz files found. Run p1_create_raw_keypoints.py first "
                     "(looked in data/raw_keypoints).")


def read_checks(npz_path):
    csv_path = npz_path.with_name(npz_path.stem + "_checks.csv")
    if not csv_path.exists():
        return None
    with open(csv_path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def to_sequence(data, n_frames):
    """(rows of frame,landmark,x,y,z,vis) -> (n_frames, 8 joints, 3) with NaN for gaps."""
    seq = np.full((n_frames, len(JOINT_INDEX), 3), np.nan, dtype=np.float32)
    frames = data[:, 0].astype(int)
    marks = data[:, 1].astype(int)
    for j, lm_id in enumerate(JOINT_INDEX):
        sel = marks == lm_id
        seq[frames[sel], j] = data[sel, 2:5]
    return seq


def fill_and_resample(seq, fps, target_fps):
    """Linear interpolation over time: fills missing frames and unifies the fps."""
    n = len(seq)
    flat = seq.reshape(n, -1)
    ok = ~np.isnan(flat).any(axis=1)
    if ok.sum() < 2:
        return None
    t = np.arange(n) / fps
    t_new = np.arange(0.0, t[-1] + 1e-9, 1.0 / target_fps)
    out = np.stack([np.interp(t_new, t[ok], flat[ok, k]) for k in range(flat.shape[1])], axis=1)
    return out.reshape(len(t_new), len(JOINT_INDEX), 3).astype(np.float32)


def make_windows(seq, window, stride):
    n = (len(seq) - window) // stride + 1
    if n <= 0:
        return np.empty((0, window) + seq.shape[1:], np.float32), np.empty((0,), int)
    starts = np.arange(n) * stride
    return np.stack([seq[s:s + window] for s in starts]), starts


def make_split(videos_by_class, n_held_out, seed, train_label="train", held_label="val"):
    """Per class: shuffle the videos (seeded) and hold out n_held_out of them."""
    rng = random.Random(seed)
    split = {}
    for cls, vids in sorted(videos_by_class.items()):
        vids = sorted(vids)
        rng.shuffle(vids)
        n_val = min(n_held_out, max(len(vids) - 1, 0))
        for i, v in enumerate(vids):
            split[v] = held_label if i < n_val else train_label
    return split


def collect_videos(raw_dir, prefix=None):
    """{video id: (class, npz path)}; the class is parsed from <class>_v<NN>."""
    videos = {}
    for p in sorted(raw_dir.glob("*.npz")):
        if p.stem.lower().startswith("demo"):
            print(f"[skip] {p.name}: demo/test video is never used for training")
            continue
        m = NAME_RE.match(p.stem)
        if not m:
            print(f"[skip] {p.name}: name must look like <class>_v<NN>, e.g. class00_v01")
            continue
        videos[f"{prefix}_{p.stem}" if prefix else p.stem] = (m.group("cls"), p)
    return videos


def main():
    global JOINT_INDEX, JOINT_NAMES
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default=None, help="Folder with the .npz files.")
    ap.add_argument("--out-dir", default=None,
                    help="Default: <raw-dir>/../dataset (or dataset_<prefix> with --extra-dir)")
    ap.add_argument("--fps", type=float, default=30.0, help="Target fps after resampling.")
    ap.add_argument("--window", type=int, default=30, help="Frames per window (at --fps).")
    ap.add_argument("--stride", type=int, default=5, help="Frames between window starts.")
    ap.add_argument("--val-per-class", type=int, default=2, help="Validation VIDEOS per class.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resplit", action="store_true",
                    help="Make a new split (otherwise splits.json is reused).")
    ap.add_argument("--extra-dir", default=None,
                    help="Folder with extra keypoints (e.g. less-precise movements). "
                         "The original split from --base-dataset-dir is kept unchanged.")
    ap.add_argument("--extra-prefix", default="subtle", help="Prefix for extra video ids.")
    ap.add_argument("--extra-train-per-class", type=int, default=3,
                    help="Extra videos per class that may be used for training; "
                         "the rest are held out (extra_val).")
    ap.add_argument("--base-dataset-dir", default="data/dataset",
                    help="Folder holding the original splits.json (used with --extra-dir).")
    ap.add_argument("--all-joints", action="store_true",
                    help="Keep all 33 MediaPipe landmarks (99 values per frame) instead of the "
                         "8 upper-body joints. Used to run the course's provided baseline MLP "
                         "(30 x 99 input). Give --out-dir so the 8-joint dataset is not overwritten.")
    args = ap.parse_args()
    if args.all_joints:
        JOINT_INDEX = list(range(33))
        JOINT_NAMES = [f"landmark_{i}" for i in range(33)]

    raw_dir = find_raw_dir(args.raw_dir)
    extra = bool(args.extra_dir)
    if args.out_dir:
        out_dir = Path(args.out_dir)
    else:
        out_dir = raw_dir.parent / (f"dataset_{args.extra_prefix}" if extra else "dataset")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- collect videos and parse the class from the file name -------------------
    videos = collect_videos(raw_dir)
    if not videos:
        raise SystemExit("No usable files. Expected names like class00_v01.npz")
    class_names = sorted({cls for cls, _ in videos.values()})
    by_class = {c: [v for v, (cc, _) in videos.items() if cc == c] for c in class_names}
    print("Classes:", ", ".join(f"{c} ({len(v)} videos)" for c, v in by_class.items()))
    if len(class_names) < 3:
        print("[warn] the guide requires at least 3 classes")
    for c, v in by_class.items():
        if len(v) < 5:
            print(f"[warn] class '{c}' has {len(v)} videos; the guide requires at least 5")

    extra_by_class = {}
    if extra:
        extra_dir = resolve_dir(args.extra_dir)
        if extra_dir is None:
            raise SystemExit(f"No .npz files found in --extra-dir: {args.extra_dir}")
        extra_videos = collect_videos(extra_dir, args.extra_prefix)
        unknown = {c for c, _ in extra_videos.values()} - set(class_names)
        for v in [v for v, (c, _) in extra_videos.items() if c in unknown]:
            print(f"[skip] {v}: class not in the original data {class_names}")
            del extra_videos[v]
        if not extra_videos:
            raise SystemExit("No usable extra videos (names like class00_v01.npz).")
        extra_by_class = {c: [v for v, (cc, _) in extra_videos.items() if cc == c]
                          for c in class_names}
        print("Extra  :", ", ".join(f"{c} ({len(v)} videos)" for c, v in extra_by_class.items()))
        for c, v in extra_by_class.items():
            if len(v) <= args.extra_train_per_class:
                print(f"[warn] class '{c}': {len(v)} extra videos but "
                      f"{args.extra_train_per_class} are for training -> too few held out")
        overlap = set(videos) & set(extra_videos)
        if overlap:
            raise SystemExit(f"Video ids collide: {sorted(overlap)}")
        videos = {**videos, **extra_videos}

    # ---- fixed split by video ----------------------------------------------------
    split_path = out_dir / "splits.json"
    if split_path.exists() and not args.resplit:
        split = json.loads(split_path.read_text(encoding="utf-8"))["split"]
        if set(split) != set(videos):
            raise SystemExit("splits.json does not match the current videos.\n"
                             "Run again with --resplit (this changes the split!).")
        print(f"Reusing split: {split_path}")
    else:
        if extra:
            base_split_file = (resolve_dir(args.base_dataset_dir, must_have_npz=False)
                               or Path(args.base_dataset_dir)) / "splits.json"
            if not base_split_file.exists():
                raise SystemExit(f"Original split not found: {base_split_file}\n"
                                 "Run build_dataset.py without --extra-dir first.")
            base_split = json.loads(base_split_file.read_text(encoding="utf-8"))["split"]
            if set(base_split) != {v for c in by_class.values() for v in c}:
                raise SystemExit("The original splits.json does not match the videos in "
                                 "--raw-dir.")
            n_train = args.extra_train_per_class
            extra_split = {}
            rng = random.Random(args.seed)
            for c, vids in sorted(extra_by_class.items()):
                vids = sorted(vids)
                rng.shuffle(vids)
                for i, v in enumerate(vids):
                    extra_split[v] = "extra_train" if i < min(n_train, len(vids) - 1) \
                        else "extra_val"
            split = {**base_split, **extra_split}
            meta = {"seed": args.seed, "extra_train_per_class": n_train,
                    "original_split_from": str(base_split_file)}
        else:
            split = make_split(by_class, args.val_per_class, args.seed)
            meta = {"seed": args.seed, "val_per_class": args.val_per_class}
        split_path.write_text(json.dumps({**meta, "split": split}, indent=2,
                                         ensure_ascii=False), encoding="utf-8")
        print(f"New split saved: {split_path}")

    # ---- per-video processing ----------------------------------------------------
    X, y, vid, spl, starts, report = [], [], [], [], [], []
    for stem, (cls, path) in sorted(videos.items()):
        z = np.load(path)
        data = z["data"]
        fps = float(z["fps"]) if "fps" in z.files else 30.0
        rows = read_checks(path)
        if data.size == 0:
            print(f"[skip] {stem}: no pose detected in any frame")
            continue
        n_frames = max(len(rows) if rows else 0, int(data[:, 0].max()) + 1)
        n_det = len(np.unique(data[:, 0]))
        seq = fill_and_resample(to_sequence(data, n_frames), fps, args.fps)
        if seq is None:
            print(f"[skip] {stem}: fewer than 2 usable frames")
            continue
        win, st = make_windows(seq, args.window, args.stride)
        label = class_names.index(cls)
        X.append(win)
        y += [label] * len(win)
        vid += [stem] * len(win)
        spl += [split[stem]] * len(win)
        starts += list(st)
        dur = n_frames / fps
        det_pct = 100.0 * n_det / n_frames
        report.append([stem, cls, split[stem], n_frames, f"{fps:.2f}", f"{dur:.1f}",
                       f"{det_pct:.1f}", len(win)])
        notes = []
        if det_pct < 90:
            notes.append(f"pose found in only {det_pct:.0f}% of frames")
        if not 4.0 <= dur <= 8.0:
            notes.append(f"duration {dur:.1f}s (planned 5-7s)")
        if len(win) == 0:
            notes.append("shorter than one window")
        if notes:
            print(f"[check] {stem}: " + "; ".join(notes))

    if not X:
        raise SystemExit("No windows were created.")
    X = np.concatenate(X).astype(np.float32)
    np.savez_compressed(
        out_dir / "windows.npz",
        X=X, y=np.array(y, dtype=np.int64), video=np.array(vid), split=np.array(spl),
        win_start=np.array(starts, dtype=np.int64), class_names=np.array(class_names),
        joint_names=np.array(JOINT_NAMES), joint_index=np.array(JOINT_INDEX),
        fps=np.float32(args.fps), window=np.int64(args.window), stride=np.int64(args.stride))
    with open(out_dir / "video_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["video", "class", "split", "frames", "fps", "duration_sec",
                    "pose_detected_pct", "windows"])
        w.writerows(report)

    # ---- summary -----------------------------------------------------------------
    y_arr, s_arr = np.array(y), np.array(spl)
    labels = [s for s in ("train", "val", "extra_train", "extra_val") if s in set(spl)]
    print(f"\nX shape: {X.shape}  (windows, frames, joints, xyz)   saved to {out_dir}")
    print(f"{'class':<10}" + "".join(f"{s + ' vid/win':>20}" for s in labels))
    for k, c in enumerate(class_names):
        cells = []
        for s in labels:
            nv = sum(1 for v in videos if videos[v][0] == c and split.get(v) == s)
            nw = int(((y_arr == k) & (s_arr == s)).sum())
            cells.append(f"{nv} / {nw}")
        print(f"{c:<10}" + "".join(f"{cell:>20}" for cell in cells))


if __name__ == "__main__":
    main()
