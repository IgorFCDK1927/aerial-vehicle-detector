import re
import shutil
from pathlib import Path

SPLITS = ["train_A", "train_B", "train_C", "train_D", "eval", "eval_2"]
TRAIN_CLIPS = ["train_A", "train_B", "train_C"]
VAL_CLIPS = ["train_D"]


def compute_iou(b1, b2):
    # b = (xc, yc, w, h)
    x1_min, y1_min = b1[0] - b1[2] / 2, b1[1] - b1[3] / 2
    x1_max, y1_max = b1[0] + b1[2] / 2, b1[1] + b1[3] / 2
    x2_min, y2_min = b2[0] - b2[2] / 2, b2[1] - b2[3] / 2
    x2_max, y2_max = b2[0] + b2[2] / 2, b2[1] + b2[3] / 2

    inter_w = max(0.0, min(x1_max, x2_max) - max(x1_min, x2_min))
    inter_h = max(0.0, min(y1_max, y2_max) - max(y1_min, y2_min))
    inter = inter_w * inter_h
    area1 = b1[2] * b1[3]
    area2 = b2[2] * b2[3]
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def load_boxes(txt_path: Path):
    if not txt_path.exists():
        return []
    boxes = []
    for line in txt_path.read_text().strip().splitlines():
        parts = line.split()
        if len(parts) == 5:
            boxes.append([float(x) for x in parts[1:]])
    return boxes


def deduplicate_boxes(boxes, iou_thresh=0.65):
    kept = []
    for box in boxes:
        if all(compute_iou(box, k) < iou_thresh for k in kept):
            kept.append(box)
    return kept


# 1. Strip Roboflow export suffixes in labels_clean
for split in SPLITS:
    clean_dir = Path(f"dataset/{split}/labels_clean")
    for p in clean_dir.glob("*_jpg.rf.*.txt"):
        new_name = re.sub(r"_jpg\.rf\.[a-f0-9]+\.txt$", ".txt", p.name)
        p.replace(clean_dir / new_name)

# 2. Deduplicate boxes and compute annotation statistics (labels_raw vs labels_clean)
print(f"{'Split':10s} | {'Frames':6s} | {'Raw':6s} | {'Clean':6s} | {'Added':6s} | {'Removed':7s}")
print("-" * 55)

for split in SPLITS:
    img_dir = Path(f"dataset/{split}/images")
    raw_dir = Path(f"dataset/{split}/labels_raw")
    clean_dir = Path(f"dataset/{split}/labels_clean")

    frames = sorted(img_dir.glob("*.jpg"))
    raw_total = clean_total = added_total = removed_total = 0

    for img_p in frames:
        stem = img_p.stem
        raw_boxes = deduplicate_boxes(load_boxes(raw_dir / f"{stem}.txt"))
        clean_boxes = deduplicate_boxes(load_boxes(clean_dir / f"{stem}.txt"))

        # Save deduplicated coordinates back to labels_clean
        lines = [f"0 {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}" for b in clean_boxes]
        (clean_dir / f"{stem}.txt").write_text("\n".join(lines))

        # Match boxes against raw pseudo-labels to track manual edits
        matched_raw = set()
        for cb in clean_boxes:
            best_iou, best_idx = 0.0, -1
            for idx, rb in enumerate(raw_boxes):
                if idx not in matched_raw:
                    iou = compute_iou(cb, rb)
                    if iou > best_iou:
                        best_iou, best_idx = iou, idx
            if best_iou >= 0.4:
                matched_raw.add(best_idx)
            else:
                added_total += 1

        removed_total += len(raw_boxes) - len(matched_raw)
        raw_total += len(raw_boxes)
        clean_total += len(clean_boxes)

    print(f"{split:10s} | {len(frames):6d} | {raw_total:6d} | {clean_total:6d} | {added_total:6d} | {removed_total:7d}")

# 3. Build YOLO dataset directory (strictly excluding eval and eval_2)
ready_dir = Path("dataset/yolo_ready")
if ready_dir.exists():
    shutil.rmtree(ready_dir)

for subset, clips in [("train", TRAIN_CLIPS), ("val", VAL_CLIPS)]:
    (ready_dir / subset / "images").mkdir(parents=True, exist_ok=True)
    (ready_dir / subset / "labels").mkdir(parents=True, exist_ok=True)
    for clip in clips:
        for img_p in Path(f"dataset/{clip}/images").glob("*.jpg"):
            shutil.copy(img_p, ready_dir / subset / "images" / img_p.name)
            lbl_p = Path(f"dataset/{clip}/labels_clean/{img_p.stem}.txt")
            if lbl_p.exists():
                shutil.copy(lbl_p, ready_dir / subset / "labels" / lbl_p.name)

yaml_content = f"""path: {ready_dir.resolve().as_posix()}
train: train/images
val: val/images

names:
  0: vehicle
"""
(ready_dir / "data.yaml").write_text(yaml_content)
print("\nDone! Dataset config saved to dataset/yolo_ready/data.yaml")