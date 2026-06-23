# 口罩规范识别系统

基于 YOLOv8 的实时口罩佩戴合规检测系统，支持摄像头/视频文件/RTSP 流输入，GPU CUDA FP16 加速推理。

## 功能

- **3分类检测**：正确佩戴 ✅ / 未正确佩戴 ⚠️ / 未佩戴 ❌
- **实时推理**：摄像头、视频文件、RTSP 流
- **GPU 加速**：CUDA + FP16 半精度推理
- **违规截图**：自动保存违规帧
- **FPS 显示**：实时帧率与统计信息

## 环境要求

- Python 3.10+
- PyTorch 2.5+
- NVIDIA GPU（4GB+ VRAM）
- CUDA 12.1+

## 安装

```bash
git clone https://github.com/zichuan0923/Mask-Regulation-Recognition-System.git
cd Mask-Regulation-Recognition-System

conda create -n mask python=3.10 -y
conda activate mask

pip install ultralytics opencv-python pillow torch torchvision
```

## 数据集

从 Kaggle 下载口罩检测数据集：

```bash
pip install kagglehub
python -c "import kagglehub; print(kagglehub.dataset_download('maalialharbi/face-mask-dataset'))"
```

将数据整理到 `dataset/` 目录。

## 训练

```bash
python scripts/train.py
```

## 实时推理

```bash
python scripts/detect_video.py --source 0          # 摄像头
python scripts/detect_video.py --source video.mp4  # 视频文件
python scripts/detect_video.py --source rtsp://xxx # RTSP流
```

双击 `run_realtime.bat` 一键启动。

### 操作按键

| 按键 | 功能 |
|------|------|
| Q | 退出 |
| S | 截图 |
| P | 暂停/继续 |

## 类别说明

| ID | 标签 | 框色 | 含义 |
|----|------|------|------|
| 0 | NO Mask! | 红色 | 未佩戴口罩 |
| 1 | Mask OK | 绿色 | 正确佩戴 |
| 2 | Bad Mask | 黄色 | 佩戴不规范 |

## 目录结构

```
├── config/mask_dataset.yaml  # 数据集配置
├── scripts/
│   ├── train.py              # 训练脚本
│   └── detect_video.py       # 实时推理
├── dataset/                  # 数据集（需下载）
├── models/                   # 训练输出
├── output/                   # 推理输出
└── run_realtime.bat          # 一键启动
```