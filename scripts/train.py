"""
口罩规范识别 - 模型训练脚本
YOLOv8n + GPU 加速训练
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

import torch
from ultralytics import YOLO


def main():
    print("=" * 60)
    print("  Mask Detection - Model Training")
    print("=" * 60)

    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print()

    dataset_dir = ROOT / "dataset"
    train_dir = dataset_dir / "images" / "train"
    val_dir = dataset_dir / "images" / "val"
    train_imgs = list(train_dir.glob("*"))
    val_imgs = list(val_dir.glob("*"))
    print(f"Train images: {len(train_imgs)}")
    print(f"Val images: {len(val_imgs)}")
    print()

    yaml_path = ROOT / "config" / "mask_dataset.yaml"
    yaml_path.write_text(f"""path: {dataset_dir.as_posix()}
train: images/train
val: images/val

names:
  0: mask
  1: no_mask
  2: improper_mask

nc: 3
""", encoding="utf-8")
    print(f"[*] Config generated: {yaml_path}")

    print("\n[*] Loading YOLOv8n pretrained weights...")
    model = YOLO("yolov8n.pt")

    print("\n[*] Training...")
    model.train(
        data=str(yaml_path),
        epochs=50,
        imgsz=640,
        batch=8,
        device=0,
        workers=2,
        optimizer="AdamW",
        lr0=0.001,
        cos_lr=True,
        warmup_epochs=3,
        weight_decay=0.0005,
        momentum=0.937,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=10.0,
        translate=0.1,
        scale=0.5,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        save=True,
        save_period=10,
        project=str(ROOT / "models"),
        name="mask_detect",
        exist_ok=True,
        pretrained=True,
        verbose=True,
        plots=True,
    )

    best_pt = ROOT / "models" / "mask_detect" / "weights" / "best.pt"
    print(f"\n[OK] Training complete! Model: {best_pt}")


if __name__ == "__main__":
    main()
