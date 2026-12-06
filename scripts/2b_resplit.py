import random
import shutil
from pathlib import Path

random.seed(42)
DEV_CLIPS = ["train_A", "train_B", "train_C", "train_D"]
ready_dir = Path("dataset/yolo_ready")

if ready_dir.exists():
    shutil.rmtree(ready_dir)

pairs = []
for clip in DEV_CLIPS:
    for img_p in sorted(Path(f"dataset/{clip}/images").glob("*.jpg")):
        lbl_p = Path(f"dataset/{clip}/labels_clean/{img_p.stem}.txt")
        if lbl_p.exists():
            pairs.append((img_p, lbl_p))

random.shuffle(pairs)
split_idx = int(len(pairs) * 0.85)
splits = {"train": pairs[:split_idx], "val": pairs[split_idx:]}

for subset, items in splits.items():
    (ready_dir / subset / "images").mkdir(parents=True, exist_ok=True)
    (ready_dir / subset / "labels").mkdir(parents=True, exist_ok=True)
    for img_p, lbl_p in items:
        shutil.copy(img_p, ready_dir / subset / "images" / img_p.name)
        shutil.copy(lbl_p, ready_dir / subset / "labels" / lbl_p.name)

yaml_content = f"""path: {ready_dir.resolve().as_posix()}
train: train/images
val: val/images

names:
  0: vehicle
"""
(ready_dir / "data.yaml").write_text(yaml_content)
print(f"Train: {len(splits['train'])} frames | Val: {len(splits['val'])} frames")