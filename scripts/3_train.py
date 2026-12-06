from pathlib import Path
from ultralytics import YOLO

# Compact YOLO11 architecture (~331k parameters, strictly < 500k)
arch_yaml = """nc: 1
scales:
  n: [0.33, 0.125, 512]

backbone:
- [-1, 1, Conv, [32, 3, 2]]
- [-1, 1, Conv, [64, 3, 2]]
- [-1, 2, C3k2, [128, False, 0.25]]
- [-1, 1, Conv, [128, 3, 2]]
- [-1, 2, C3k2, [256, False, 0.25]]
- [-1, 1, Conv, [256, 3, 2]]
- [-1, 2, C3k2, [256, True]]
- [-1, 1, Conv, [512, 3, 2]]
- [-1, 2, C3k2, [512, True]]
- [-1, 1, SPPF, [512, 5]]
- [-1, 1, C2PSA, [512]]

head:
- [-1, 1, nn.Upsample, [None, 2, "nearest"]]
- [[-1, 6], 1, Concat, [1]]
- [-1, 2, C3k2, [256, False]]

- [-1, 1, nn.Upsample, [None, 2, "nearest"]]
- [[-1, 4], 1, Concat, [1]]
- [-1, 2, C3k2, [128, False]]

- [-1, 1, Conv, [128, 3, 2]]
- [[-1, 13], 1, Concat, [1]]
- [-1, 2, C3k2, [256, False]]

- [-1, 1, Conv, [256, 3, 2]]
- [[-1, 10], 1, Concat, [1]]
- [-1, 2, C3k2, [512, True]]

- [[16, 19, 22], 1, Detect, [nc]]
"""

Path("scripts/yolo11_sub500k.yaml").write_text(arch_yaml)

model = YOLO("scripts/yolo11_sub500k.yaml")
total_params = sum(p.numel() for p in model.model.parameters())
print(f"Model parameters: {total_params:,} (limit: 500,000)")
assert total_params < 500_000, "Exceeded 500k parameter limit!"

model.train(
    data="dataset/yolo_ready/data.yaml",
    epochs=120,
    imgsz=640,
    batch=8,
    optimizer="SGD",
    lr0=0.01,
    lrf=0.01,
    warmup_epochs=5.0,
    device="cpu",
    project="runs/detect",
    name="aerial_sub500k_v2",
    mosaic=1.0,
    scale=0.5,
    fliplr=0.5,
    hsv_v=0.4,
)