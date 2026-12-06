import cv2
from pathlib import Path

out_dir = Path("dataset/eval_2/images")
out_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture("videos/eval_2.mp4")
orig_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
step = max(1, round(orig_fps / 2.0))  # 2 photos/sec

idx = saved = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    if idx % step == 0:
        cv2.imwrite(str(out_dir / f"eval_2_{saved:04d}.jpg"), frame)
        saved += 1
    idx += 1
cap.release()
print(f"eval_2: saved {saved} frames (Actual FPS: {orig_fps / step:.2f})")