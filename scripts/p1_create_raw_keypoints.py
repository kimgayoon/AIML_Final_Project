"""Extract local videos using the course's MediaPipe Pose settings.

Paths are relative to this project, not the terminal's working directory.
The NPZ 'data' columns remain: frame, landmark, x, y, z, visibility.
"""
import argparse
import csv
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
CHECK_JOINTS = {
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
}
CONNECTIONS = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
               (11, 23), (12, 24), (23, 24)]
# A diagnostic cutoff, NOT a medical threshold or an accuracy measurement.
VISIBILITY = 0.5
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv", ".webm", ".mpg", ".mpeg"}


def project_path(value):
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


def is_visible(lm):
    return lm.visibility >= VISIBILITY and 0 <= lm.x < 1 and 0 <= lm.y < 1


def draw_preview(frame, landmarks, frame_idx, usable):
    if landmarks:
        points = landmarks.landmark
        h, w = frame.shape[:2]
        for a, b in CONNECTIONS:
            if is_visible(points[a]) and is_visible(points[b]):
                pa = (int(points[a].x * w), int(points[a].y * h))
                pb = (int(points[b].x * w), int(points[b].y * h))
                cv2.line(frame, pa, pb, (0, 220, 0), 3)
        for index in CHECK_JOINTS.values():
            lm = points[index]
            if is_visible(lm):
                cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 5, (0, 255, 255), -1)
    cv2.putText(frame, f"Frame {frame_idx} | visible checkpoints: {usable}/8",
                (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
    return frame


def extract_3d_keypoints(video_path, out_dir, preview_dir, make_preview=True):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open video: {video_path.name}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(fps) or fps <= 0:
        cap.release()
        raise RuntimeError(f"Cannot read FPS: {video_path.name}")
    rows, checks = [], []
    frame_idx, detected = 0, 0
    writer = None
    preview_path = preview_dir / f"{video_path.stem}_check.mp4"
    try:
        # Reset tracking for each independent video. Original course settings.
        with mp.solutions.pose.Pose(
            static_image_mode=False, model_complexity=2,
            smooth_landmarks=True, enable_segmentation=False,
            min_detection_confidence=0.5, min_tracking_confidence=0.5,
        ) as pose_model:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                result = pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                has_pose = result.pose_world_landmarks is not None
                check = {"frame": frame_idx, "pose_detected": int(has_pose)}
                for name, index in CHECK_JOINTS.items():
                    check[name] = int(
                        has_pose and result.pose_landmarks is not None
                        and is_visible(result.pose_landmarks.landmark[index])
                    )
                checks.append(check)
                if has_pose:
                    detected += 1
                    for index, lm in enumerate(result.pose_world_landmarks.landmark):
                        rows.append([frame_idx, index, lm.x, -lm.y, lm.z, lm.visibility])
                if make_preview:
                    if writer is None:
                        h, w = frame.shape[:2]
                        writer = cv2.VideoWriter(str(preview_path),
                                                 cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                        if not writer.isOpened():
                            print(f"  [warn] Cannot create preview video: {preview_path.name}")
                            writer.release()
                            writer = None
                            make_preview = False  # don't retry on every frame
                    if writer is not None:
                        usable = sum(check[name] for name in CHECK_JOINTS)
                        writer.write(draw_preview(frame, result.pose_landmarks,
                                                  frame_idx, usable))
                frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if frame_idx == 0:
        raise RuntimeError(f"No frames could be read: {video_path.name}")

    # Save keypoints: columns = frame, landmark, x, y, z, visibility
    data = np.array(rows, dtype=np.float32).reshape(-1, 6)
    npz_path = out_dir / f"{video_path.stem}.npz"
    np.savez_compressed(npz_path, data=data, fps=fps)

    # Save per-frame checkpoint visibility report
    csv_path = out_dir / f"{video_path.stem}_checks.csv"
    fieldnames = ["frame", "pose_detected", *CHECK_JOINTS.keys()]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv_writer = csv.DictWriter(f, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(checks)

    return {
        "video": video_path.name,
        "frames": frame_idx,
        "detected": detected,
        "fps": fps,
        "npz": npz_path,
    }


def find_videos(input_dir):
    return sorted(p for p in input_dir.iterdir()
                  if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)


def resolve_input_dir(value):
    """Find the folder that actually contains videos.

    Order: --input-dir (if given), <project>/videos, <current folder>/videos.
    """
    if value:
        candidates = [project_path(value), Path.cwd() / Path(value).expanduser()]
    else:
        candidates = [ROOT / "videos", Path.cwd() / "videos"]
    for folder in candidates:
        if folder.is_dir() and find_videos(folder):
            return folder
    lines = "\n".join(f"  - {c}" for c in candidates)
    raise SystemExit(
        "No video files found. Put videos (.mp4, .mov, ...) in one of:\n" + lines
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", default=None,
                        help="Folder with input videos (default: <project>/videos).")
    parser.add_argument("--out-dir", default=None,
                        help="Folder for NPZ/CSV output (default: <videos parent>/data/raw_keypoints).")
    parser.add_argument("--preview-dir", default=None,
                        help="Folder for preview videos (default: <videos parent>/data/previews).")
    parser.add_argument("--no-preview", action="store_true",
                        help="Skip writing preview videos.")
    args = parser.parse_args()

    input_dir = resolve_input_dir(args.input_dir)
    base = input_dir.parent
    out_dir = project_path(args.out_dir) if args.out_dir else base / "data" / "raw_keypoints"
    preview_dir = project_path(args.preview_dir) if args.preview_dir else base / "data" / "previews"
    out_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)

    videos = find_videos(input_dir)
    print(f"Input : {input_dir}")
    print(f"Output: {out_dir}")
    print(f"Found {len(videos)} video(s)")

    done, failed = 0, 0
    for video in videos:
        print(f"Processing: {video.name}")
        try:
            info = extract_3d_keypoints(video, out_dir, preview_dir,
                                        make_preview=not args.no_preview)
        except Exception as err:  # keep going with the other videos
            failed += 1
            print(f"  [skip] {type(err).__name__}: {err}")
            continue
        done += 1
        rate = 100.0 * info["detected"] / info["frames"]
        print(f"  frames={info['frames']}  pose detected={info['detected']} "
              f"({rate:.1f}%)  fps={info['fps']:.2f}")
        print(f"  saved: {info['npz']}")
    print(f"Done: {done} succeeded, {failed} failed")


if __name__ == "__main__":
    main()
