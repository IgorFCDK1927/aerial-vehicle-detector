import cv2
from pathlib import Path

VIDEOS = {
    "train_A": "videos/8968356.mp4",
    "train_B": "videos/5382494.mp4",
    "train_C": "videos/8457857.mp4",
    "train_D": "videos/3405804.mp4",
    "eval":    "videos/32179597.mp4",
}

# Target extraction rate in frames per second
TARGET_FPS = {
    "train_A": 1.5,
    "train_B": 1.5,
    "train_C": 1.5,
    "train_D": 1.5,
    "eval":    3.0,  # Higher rate for more accurate Time to first detection measurement
}

for name, video_path in VIDEOS.items():
    out_dir = Path(f"dataset/{name}/images")
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / orig_fps

    # Frame sampling step
    step = max(1, round(orig_fps / TARGET_FPS[name]))
    # Effective FPS after step rounding (used for timing metrics)
    actual_fps = orig_fps / step

    frame_idx = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % step == 0:
            # Save sequentially indexed frames
            out_path = out_dir / f"{name}_{saved_count:04d}.jpg"
            cv2.imwrite(str(out_path), frame)
            saved_count += 1
        frame_idx += 1

    cap.release()
    print(
        f"{name:8s} | Duration: {duration_sec:5.1f}s | "
        f"Orig FPS: {orig_fps:4.1f} -> Actual FPS: {actual_fps:4.2f} | "
        f"Saved frames: {saved_count}"
    )