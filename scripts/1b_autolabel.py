import shutil
import torch
from pathlib import Path
from ultralytics import YOLOWorld
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

SPLITS = ["train_B", "train_C", "train_D", "eval", "eval_2"]
DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
print(f"Using device: {DEVICE}")

# Fast open-vocabulary detector with a low confidence threshold for small vehicles at 200-400 m
yolo_world = YOLOWorld("yolov8s-worldv2.pt")
yolo_world.set_classes(["car", "vehicle", "truck", "bus", "van"])
yolo_world.save("yolov8s-worldv2-vehicle.pt")

detection_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics",
    model_path="yolov8s-worldv2-vehicle.pt",
    confidence_threshold=0.10,
    device=DEVICE,
)

for split in SPLITS:
    img_dir = Path(f"dataset/{split}/images")
    raw_dir = Path(f"dataset/{split}/labels_raw")
    clean_dir = Path(f"dataset/{split}/labels_clean")
    raw_dir.mkdir(parents=True, exist_ok=True)
    clean_dir.mkdir(parents=True, exist_ok=True)

    total_boxes = 0
    for img_path in sorted(img_dir.glob("*.jpg")):
        result = get_sliced_prediction(
            str(img_path),
            detection_model,
            slice_height=640,
            slice_width=640,
            overlap_height_ratio=0.2,
            overlap_width_ratio=0.2,
            verbose=0,
        )
        w_img, h_img = result.image_width, result.image_height
        lines = []
        for pred in result.object_prediction_list:
            x1, y1, x2, y2 = pred.bbox.to_xyxy()
            xc = ((x1 + x2) / 2) / w_img
            yc = ((y1 + y2) / 2) / h_img
            w = (x2 - x1) / w_img
            h = (y2 - y1) / h_img
            lines.append(f"0 {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

        total_boxes += len(lines)
        txt_name = f"{img_path.stem}.txt"
        (raw_dir / txt_name).write_text("\n".join(lines))
        shutil.copy(raw_dir / txt_name, clean_dir / txt_name)

    print(f"{split:8s} | Auto-labeled: {total_boxes} vehicles")