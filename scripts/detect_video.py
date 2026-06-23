"""
口罩规范识别 - 视频流实时加速推理系统

功能:
  - 读取摄像头/视频文件/RTSP 流
  - 实时检测口罩佩戴是否合规
  - 3分类: 正确佩戴 / 未正确佩戴 / 未佩戴
  - GPU 加速推理 (CUDA + FP16)
  - FPS 实时显示
"""
import os
import sys
import time
from pathlib import Path
from datetime import datetime
from collections import deque

import cv2
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent

CLASS_NAMES = {
    0: {"en": "NO Mask!",     "color": (0, 0, 255)},
    1: {"en": "Mask OK",      "color": (0, 255, 0)},
    2: {"en": "Bad Mask",     "color": (0, 255, 255)},
}

ALERT_CONFIDENCE = 0.5
ALERT_COOLDOWN = 3.0
SAVE_VIOLATION = True
VIOLATION_DIR = ROOT / "output" / "violations"
VIOLATION_DIR.mkdir(parents=True, exist_ok=True)


def _get_chinese_font(size=20):
    font_paths = [
        "C:/Windows/Fonts/msyh.ttc",
        "C:/Windows/Fonts/simhei.ttf",
        "C:/Windows/Fonts/SimSun.ttc",
    ]
    for fp in font_paths:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


class MaskDetector:
    def __init__(self, model_path: str, device: str = "0", conf: float = 0.35):
        self.conf = conf
        self.device = device

        if not Path(model_path).exists():
            candidates = [
                ROOT / "models" / "mask_detect" / "weights" / "best.pt",
                ROOT / "models" / "best.pt",
            ]
            for c in candidates:
                if c.exists():
                    model_path = str(c)
                    break
            else:
                model_path = "yolov8n.pt"

        print(f"[*] Loading model: {model_path}")
        self.model = YOLO(model_path)
        print(f"[*] Device: {'GPU' if device == '0' else 'CPU'}, Model ready")

        self.alert_history = {}
        self.fps_buffer = deque(maxlen=30)
        self.stats = {"total_frames": 0, "total_detections": 0,
                      "violations": 0, "start_time": time.time()}
        self.font = _get_chinese_font(18)
        self.font_big = _get_chinese_font(28)
        print("[OK] Detector ready")

    @staticmethod
    def _iou(boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[2], boxB[2])
        yB = min(boxA[3], boxB[3])
        inter = max(0, xB - xA) * max(0, yB - yA)
        areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
        areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
        return inter / (areaA + areaB - inter + 1e-6)

    def detect(self, frame: np.ndarray):
        self.stats["total_frames"] += 1

        results = self.model(
            frame, conf=self.conf, device=self.device,
            half=True, verbose=False, iou=0.3, max_det=50,
        )

        detections = []
        if results[0].boxes is not None:
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                conf_val = float(box.conf[0])
                xyxy = box.xyxy[0].cpu().numpy()
                if conf_val >= self.conf:
                    detections.append({
                        "class_id": cls_id,
                        "confidence": conf_val,
                        "bbox": xyxy.astype(int).tolist(),
                    })

        detections.sort(key=lambda d: d["confidence"], reverse=True)
        filtered = []
        for det in detections:
            overlap = False
            for kept in filtered:
                if self._iou(det["bbox"], kept["bbox"]) > 0.5:
                    overlap = True
                    break
            if not overlap:
                filtered.append(det)

        self.stats["total_detections"] += len(filtered)
        annotated = self._draw_results(frame, filtered)
        return annotated, filtered

    def _draw_results(self, frame: np.ndarray, detections: list) -> np.ndarray:
        h, w = frame.shape[:2]
        now = time.time()

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            cls_id = det["class_id"]
            info = CLASS_NAMES[cls_id]
            color = info["color"]
            label_en = f"{info['en']} {det['confidence']:.2f}"

            t = max(2, min(w, h) // 400)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, t)

            (tw, th), _ = cv2.getTextSize(label_en, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1 - 2), color, -1)
            cv2.putText(frame, label_en, (x1 + 3, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

            if cls_id in (0, 2):
                person_key = f"{x1}_{y1}"
                if person_key not in self.alert_history or \
                   (now - self.alert_history[person_key]) > ALERT_COOLDOWN:
                    self.alert_history[person_key] = now
                    self.stats["violations"] += 1
                    if SAVE_VIOLATION:
                        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
                        cv2.imwrite(str(VIOLATION_DIR / f"{info['en']}_{ts}.jpg"), frame)

        self._draw_status_bar(frame)
        return frame

    def _draw_status_bar(self, frame: np.ndarray):
        now = time.time()
        self.fps_buffer.append(now)
        fps = len(self.fps_buffer) / (self.fps_buffer[-1] - self.fps_buffer[0]) \
              if len(self.fps_buffer) >= 2 else 0

        elapsed = now - self.stats["start_time"]
        elapsed_str = f"{int(elapsed // 3600):02d}:{int((elapsed % 3600) // 60):02d}:{int(elapsed % 60):02d}"

        panel = Image.new("RGBA", (frame.shape[1], 60), (20, 20, 20, 220))
        draw = ImageDraw.Draw(panel)

        gpu_info = f"GPU: {torch.cuda.get_device_name(0)[:25]}" if torch.cuda.is_available() else "GPU: N/A"
        lines = [
            f"FPS: {fps:.1f}  |  Runtime: {elapsed_str}  |  Frame: {self.stats['total_frames']}",
            f"Detections: {self.stats['total_detections']}  |  Violations: {self.stats['violations']}  |  {gpu_info}",
        ]
        for i, line in enumerate(lines):
            draw.text((10, 2 + i * 22), line, font=self.font, fill=(200, 200, 200))

        draw.text((frame.shape[1] - 130, 2), "CUDA FP16", font=self.font, fill=(0, 255, 100))

        panel_np = np.array(panel)
        mask = panel_np[:, :, 3] / 255.0
        frame[:60, :, :] = (frame[:60, :, :] * (1 - mask[:, :, np.newaxis]) +
                            panel_np[:, :, :3] * mask[:, :, np.newaxis]).astype(np.uint8)


class VideoStream:
    def __init__(self, source=0):
        self.source = source
        self.cap = None

    def open(self):
        s = int(self.source) if str(self.source).isdigit() else self.source
        self.cap = cv2.VideoCapture(s)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open: {s}")
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[*] Source: {s}, {self.width}x{self.height}")
        return self

    def read(self):
        ret, frame = self.cap.read()
        return frame if ret else None

    def release(self):
        if self.cap:
            self.cap.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Mask Regulation Recognition System")
    parser.add_argument("--source", "-s", default="0",
                        help="Video source: 0=camera, video file path, rtsp://...")
    parser.add_argument("--model", "-m",
                        default=str(ROOT / "models" / "mask_detect" / "weights" / "best.pt"),
                        help="Model path")
    parser.add_argument("--conf", "-c", type=float, default=0.35,
                        help="Confidence threshold")
    parser.add_argument("--device", "-d", default="0",
                        help="Device: 0=GPU, cpu=CPU")
    args = parser.parse_args()

    print("=" * 60)
    print("  Mask Detection - Real-time Inference System")
    print("=" * 60)

    detector = MaskDetector(args.model, device=args.device, conf=args.conf)
    stream = VideoStream(args.source).open()

    print("\n[*] Running... Q=Quit  S=Screenshot  P=Pause")
    print("-" * 60)

    paused = False
    try:
        while True:
            if not paused:
                frame = stream.read()
                if frame is None:
                    break
                annotated, dets = detector.detect(frame)
                cv2.imshow("Mask Detection", annotated)

            k = cv2.waitKey(1) & 0xFF
            if k == ord('q'):
                break
            elif k == ord('s'):
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(str(ROOT / "output" / f"snap_{ts}.jpg"), annotated)
                print(f"[Screenshot] output/snap_{ts}.jpg")
            elif k == ord('p'):
                paused = not paused
    except KeyboardInterrupt:
        pass
    finally:
        stream.release()
        elapsed = time.time() - detector.stats["start_time"]
        print("\n" + "=" * 60)
        print(f"  Runtime:    {elapsed:.1f}s")
        print(f"  Frames:     {detector.stats['total_frames']}")
        print(f"  Avg FPS:    {detector.stats['total_frames'] / max(elapsed, 0.1):.1f}")
        print(f"  Detections: {detector.stats['total_detections']}")
        print(f"  Violations: {detector.stats['violations']}")
        print("=" * 60)


if __name__ == "__main__":
    main()
