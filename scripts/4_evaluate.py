import time
import numpy as np
from pathlib import Path
from ultralytics import YOLO

WEIGHTS_PATH = Path("weights/best.pt")
assert WEIGHTS_PATH.exists(), f"Weights file not found: {WEIGHTS_PATH}"
print(f"Loaded weights: {WEIGHTS_PATH}")

EVAL_SPLITS = ["eval", "eval_2"]
IMGSZ = 640          # Native training resolution (fast on CPU + consistent object scale)
CONF_EVAL = 0.01     # Full PR-curve sweep for accurate AP@50 calculation
CONF_OPER = 0.22     # Operating confidence threshold (synced with 4b_task_metrics.py & README.md)
IOU_THRESH = 0.50

# Apparent object size threshold (max bounding box side relative to frame):
# In eval (near-range) and foreground of eval_2, vehicles are >= 0.022 (~24+ px at 1080p) -> 0-200 m
# In background/horizon of eval_2, vehicles are < 0.022 (< 24 px) -> 200-400 m
SIZE_SPLIT_THRESH = 0.022


def xywh_to_xyxy(box):
    xc, yc, w, h = box
    return [xc - w / 2, yc - h / 2, xc + w / 2, yc + h / 2]


def compute_iou(b1, b2):
    x1 = max(b1[0], b2[0])
    y1 = max(b1[1], b2[1])
    x2 = min(b1[2], b2[2])
    y2 = min(b1[3], b2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    union = a1 + a2 - inter
    return inter / union if union > 0 else 0.0


def compute_ap50(gt_by_img, preds_all):
    """Compute AP@50 (interpolated area under the PR curve) and P/R/F1 at CONF_OPER."""
    total_gt = sum(len(v) for v in gt_by_img.values())
    if total_gt == 0:
        return 0.0, 0.0, 0.0, 0.0, 0

    preds_sorted = sorted(preds_all, key=lambda x: x["conf"], reverse=True)
    matched = {img_id: np.zeros(len(boxes), dtype=bool) for img_id, boxes in gt_by_img.items()}

    tp = np.zeros(len(preds_sorted))
    fp = np.zeros(len(preds_sorted))

    for i, p in enumerate(preds_sorted):
        img_id = p["img_id"]
        gts = gt_by_img.get(img_id, [])
        best_iou, best_j = 0.0, -1
        for j, gt_box in enumerate(gts):
            iou = compute_iou(p["box"], gt_box)
            if iou > best_iou:
                best_iou, best_j = iou, j

        if best_iou >= IOU_THRESH and best_j >= 0 and not matched[img_id][best_j]:
            tp[i] = 1.0
            matched[img_id][best_j] = True
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / total_gt
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)

    # All-point interpolation AP
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap50 = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    # Operating metrics at CONF_OPER
    oper_mask = [p["conf"] >= CONF_OPER for p in preds_sorted]
    if any(oper_mask):
        last_idx = max(i for i, m in enumerate(oper_mask) if m)
        p_op = float(precisions[last_idx])
        r_op = float(recalls[last_idx])
        f1_op = 2 * p_op * r_op / (p_op + r_op) if (p_op + r_op) > 0 else 0.0
    else:
        p_op = r_op = f1_op = 0.0

    return ap50, p_op, r_op, f1_op, total_gt


model = YOLO(WEIGHTS_PATH)
total_params = sum(p.numel() for p in model.model.parameters())
model_size_mb = WEIGHTS_PATH.stat().st_size / (1024 * 1024)

gt_zones = {"all": {}, "0-200m": {}, "200-400m": {}}
pred_zones = {"all": [], "0-200m": [], "200-400m": []}

vis_dir = Path("runs/eval_visuals")
vis_dir.mkdir(parents=True, exist_ok=True)

infer_times = []
total_frames = 0

for split in EVAL_SPLITS:
    img_dir = Path(f"dataset/{split}/images")
    lbl_dir = Path(f"dataset/{split}/labels_clean")

    for idx, img_p in enumerate(sorted(img_dir.glob("*.jpg"))):
        img_id = f"{split}/{img_p.stem}"
        total_frames += 1

        # 1. Load ground truth and split into 0-200m / 200-400m distance bands
        gt_all, gt_near, gt_far = [], [], []
        lbl_p = lbl_dir / f"{img_p.stem}.txt"
        if lbl_p.exists():
            for line in lbl_p.read_text().strip().splitlines():
                parts = [float(x) for x in line.split()]
                if len(parts) == 5:
                    _, xc, yc, w, h = parts
                    xyxy = xywh_to_xyxy((xc, yc, w, h))
                    gt_all.append(xyxy)
                    if split == "eval" or max(w, h) >= SIZE_SPLIT_THRESH:
                        gt_near.append(xyxy)
                    else:
                        gt_far.append(xyxy)

        gt_zones["all"][img_id] = gt_all
        gt_zones["0-200m"][img_id] = gt_near
        gt_zones["200-400m"][img_id] = gt_far

        # 2. Run model inference
        t0 = time.perf_counter()
        res = model.predict(str(img_p), imgsz=IMGSZ, conf=CONF_EVAL, verbose=False)[0]
        infer_times.append((time.perf_counter() - t0) * 1000.0)

        # Save sample visualizations for inspection
        if idx % 15 == 0:
            res.save(filename=str(vis_dir / f"{split}_{img_p.name}"))

        if res.boxes is not None and len(res.boxes) > 0:
            boxes_xyxyn = res.boxes.xyxyn.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            for box, conf in zip(boxes_xyxyn, confs):
                w_p = box[2] - box[0]
                h_p = box[3] - box[1]
                item = {"img_id": img_id, "box": box.tolist(), "conf": float(conf)}
                pred_zones["all"].append(item)
                if split == "eval" or max(w_p, h_p) >= SIZE_SPLIT_THRESH:
                    pred_zones["0-200m"].append(item)
                else:
                    pred_zones["200-400m"].append(item)

print("\n" + "=" * 72)
print(f"MODEL: YOLO11-sub500k | Parameters: {total_params:,} | Size: {model_size_mb:.1f} MB")
print(f"TEST SET: eval + eval_2 ({total_frames} frames) | imgsz={IMGSZ} | conf={CONF_OPER}")
print(f"Average CPU inference time: {np.mean(infer_times):.1f} ms/frame ({1000 / np.mean(infer_times):.1f} FPS)")
print("=" * 72)
print(f"{'Range':12s} | {'GT Count':8s} | {'AP@50':8s} | {'Precision':9s} | {'Recall':8s} | {'F1':8s}")
print("-" * 72)

for zone in ["all", "0-200m", "200-400m"]:
    ap50, p, r, f1, n_gt = compute_ap50(gt_zones[zone], pred_zones[zone])
    print(f"{zone:12s} | {n_gt:8d} | {ap50:8.4f} | {p:9.4f} | {r:8.4f} | {f1:8.4f}")
print("=" * 72)