@'
# Aerial Vehicle Detector (< 500k Parameters)

A lightweight aerial vehicle detector (`vehicle` class) built under a strict `< 500,000` parameter budget for onboard/CPU execution and evaluated across **0–200 m** and **200–400 m** distance bands.

## 1. Data

Six Pexels aerial clips were sampled at `2 FPS` (`scripts/1_extract_and_autolabel.py`, `scripts/1a_extract_eval2.py`). No external aerial datasets (VisDrone, UAVDT, AU-AIR) were used.

| Split | Role | Pexels ID | Frames | Scene Description |
| :--- | :--- | :--- | :---: | :--- |
| `train_A` | Train / Val | `8968356` | 29 | Highway interchange, perspective to horizon (0–400 m) |
| `train_B` | Train / Val | `5382494` | 47 | Rural highway, light traffic, perspective to horizon (0–400 m) |
| `train_C` | Train / Val | `8457857` | 26 | Simple highway, top-down view (0–200 m) |
| `train_D` | Train / Val | `3405804` | 37 | Urban intersection, nadir view (0–200 m) |
| `eval` | Test (held-out) | `32179597` | 92 | City highway, daytime close-range view (0–200 m) |
| `eval_2` | Test (held-out) | [34775654](https://www.pexels.com/video/aerial-view-of-modern-highway-interchange-in-autumn-34775654/) | 41 | Highway interchange with horizon perspective (0–400 m) |

* **Rule 4 Compliance (`eval_2`):** Because the provided `eval` clip (`32179597`) contains vehicles exclusively within `0–200 m`, an isolated clip (`eval_2`, ID `34775654`) was added to measure the `200–400 m` band. Both `eval` and `eval_2` were strictly excluded from all training and hyperparameter decisions.

## 2. Labels

1. **Model-Assisted Initial Labeling (`scripts/1b_autolabel.py`):** Generated pseudo-labels using open-vocabulary `YOLOv8s-Worldv2` (`classes: car, vehicle, truck, bus, van`) with **SAHI** sliced inference (`640×640` slices, `0.2` overlap, `conf=0.10`) to detect small distant vehicles.
2. **Manual Review & Deduplication (`scripts/2_prepare_dataset.py`):** Manually reviewed and added missed vehicles in Roboflow (`train_A`), followed by programmatic NMS deduplication (`IoU > 0.65`) across overlapping SAHI slice boundaries.

| Split | Frames | Model Raw | Final Clean | Manually Added | Removed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `train_A` | 29 | 569 | 853 | +284 | 0 |
| `train_B` | 47 | 551 | 551 | 0 | 0 |
| `train_C` | 26 | 734 | 734 | 0 | 0 |
| `train_D` | 37 | 654 | 654 | 0 | 0 |
| `eval` | 92 | 257 | 257 | 0 | 0 |
| `eval_2` | 41 | 2071 | 2071 | 0 | 0 |

## 3. Training

* **Architecture (`scripts/yolo11_sub500k.yaml`):** Scaled down YOLO11 (`depth=0.33`, `width=0.125`, `max_channels=512`, `nc=1`). Standard `YOLO11n` has ~2.6M parameters; reducing channel width to `0.125` brought the model to **330,935 parameters** (328,721 fused, `1.3 GFLOPs`, `0.9 MB` in `weights/best.pt`), 33.8% under the `500,000` limit.
* **Training Protocol (`scripts/2b_resplit.py`, `scripts/3_train.py`):** Split `train_A–D` 85%/15% into 118 train and 21 val frames. Trained from scratch for 120 epochs at `imgsz=640`, `batch=8`, `SGD (lr0=0.01)`, with `mosaic=1.0`, `scale=0.5`, `fliplr=0.5`, and `hsv_v=0.4`. Validation reached `mAP@50 = 0.103`, and operating confidence `conf = 0.22` was fixed on validation before running `eval`.

## 4. Evaluation Setup & Distance Assumptions

* **Distance Estimation Geometry:** Using a pinhole camera model $p = \frac{f \cdot L}{D}$, assuming an average passenger vehicle length $L \approx 4.5\text{ m}$ and a typical aerial drone horizontal $\text{FOV} \approx 82^\circ$ at $1920\times1080$ resolution ($f = \frac{1920}{2 \tan(41^\circ)} \approx 1104\text{ px}$):
  * At $D = 200\text{ m}$, apparent vehicle size is $p \approx \frac{1104 \cdot 4.5}{200} \approx 24.8\text{ px}$ ($\approx 2.2\%$ of frame width).
  * Boxes with $\max(w, h) \ge 24\text{ px}$ (and all close-range `eval` frames) are assigned to **0–200 m**; boxes $< 24\text{ px}$ in `eval_2` are assigned to **200–400 m**.
* **Protocol (`scripts/4_evaluate.py`, `scripts/4b_task_metrics.py`):** Evaluated across all 133 held-out frames (`eval` + `eval_2`, 2,328 GT boxes) at `imgsz=640`, `IoU = 0.50`, `conf = 0.22`.

## 5. Results & Visual Examples

| METRIC | 0–200 m | 200–400 m |
| :--- | :---: | :---: |
| **Detection rate** `TP / (TP + FN)` | 0.07 | 0.00 |
| **Precision** `TP / (TP + FP)` | 0.18 | 0.00 |
| **False alarms / min** `FP × 60 / N_frames` | 102.5 | 2.9 |
| **Time to first detection** `seconds` | 0.5 | N/A |
| **mAP@0.5** *(bonus)* | 0.0438 | 0.0008 |

* **Runtime:** **223–249 ms/frame (4.0–4.5 FPS)** end-to-end on CPU (Intel Core i7-7600U) at `imgsz=640` (~26.7 ms pure forward pass).
* **Detector Video on `eval` (`conf=0.22`, 4 FPS):** [assets/demo_eval.mp4](assets/demo_eval.mp4)

| Near-Range (`eval`, Green=GT, Blue=Pred) | Horizon Perspective (`eval_2`, Green=GT, Blue=Pred) |
| :---: | :---: |
| ![Eval Sample](assets/demo_eval.jpg) | ![Eval 2 Sample](assets/demo_eval_1.jpg) |

## 6. Error Analysis, Decisions & What Next

* **Why Numbers Are Low (Honest Diagnosis):**
  1. **Box Fragmentation (`0–200 m`):** With 330k parameters trained from random initialization on 118 frames, the detector splits large vehicles into sub-parts (e.g., hood vs. cabin). Each fragment falls below `IoU >= 0.50` against the full GT box, simultaneously counting as an FN and an FP.
  2. **Sub-pixel Targets (`200–400 m`):** Resizing `1920×1080` frames to `640×640` shrinks distant vehicles to 3–5 pixels, which vanish across P3–P5 strides while high-contrast highway signs trigger false positives.
  3. **Pseudo-label Noise in `eval_2`:** Because `eval_2` was not manually cleaned, occasional oversized SAHI teacher boxes remain in `labels_clean`, depressing formal recall.
* **What We Decided Not to Do (and Why):**
  * Did not run SAHI tiled inference at test time — it would multiply CPU latency by 6–9× and violate onboard real-time constraints.
  * Did not tune `conf` or epochs on `eval` to preserve strict Rule 1 isolation.
  * Did not manually re-annotate all 2,071 distant boxes in `eval_2` to stay within the ~8-hour task timebox.
* **What Next:** Distill features from a frozen `YOLOv8x-Worldv2` teacher onto the 330k student, add a P2 (stride 4) detection head for small objects, and export to OpenVINO INT8 for 3–4× faster CPU inference.

## Reproduction

```bash
pip install -r requirements.txt
python scripts/2_prepare_dataset.py
python scripts/2b_resplit.py
python scripts/3_train.py
python scripts/4_evaluate.py
python scripts/4b_task_metrics.py
