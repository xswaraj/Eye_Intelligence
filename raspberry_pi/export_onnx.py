import os
import glob
import time
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from safetensors.torch import load_file
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

WEIGHTS_PATH = "l2cs_gaze360_resnet50.safetensors"
LANDMARKER_PATH = "face_landmarker.task"
ONNX_FP32_PATH = "l2cs_gaze360_resnet50.onnx"
ONNX_INT8_PATH = "l2cs_gaze360_resnet50_int8.onnx"


class L2CS(models.resnet.ResNet):
    def __init__(self, num_bins=90):
        super().__init__(models.resnet.Bottleneck, [3, 4, 6, 3])
        self.fc_yaw_gaze = nn.Linear(512 * 4, num_bins)
        self.fc_pitch_gaze = nn.Linear(512 * 4, num_bins)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.fc_yaw_gaze(x), self.fc_pitch_gaze(x)


def logits_to_deg(yaw_logits, pitch_logits):
    idx = np.arange(90, dtype=np.float32)
    yaw_probs = np.exp(yaw_logits - np.max(yaw_logits, axis=1, keepdims=True))
    yaw_probs /= np.sum(yaw_probs, axis=1, keepdims=True)
    pitch_probs = np.exp(pitch_logits - np.max(pitch_logits, axis=1, keepdims=True))
    pitch_probs /= np.sum(pitch_probs, axis=1, keepdims=True)
    yaw_deg = float(np.sum(yaw_probs * idx) * 4.0 - 180.0)
    pitch_deg = float(np.sum(pitch_probs * idx) * 4.0 - 180.0)
    return yaw_deg, pitch_deg


def get_sample_face_crops(max_samples=25):
    videos = sorted(glob.glob("sessions/**/*.avi", recursive=True) + glob.glob("sessions/**/*.mp4", recursive=True))
    if not videos or not os.path.exists(LANDMARKER_PATH):
        return []

    preprocess = transforms.Compose([
        transforms.Resize((448, 448)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    options = vision.FaceLandmarkerOptions(
        base_options=python.BaseOptions(model_asset_path=LANDMARKER_PATH),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=1,
    )

    tensors = []
    cap = cv2.VideoCapture(videos[0])
    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        step = 0
        while len(tensors) < max_samples:
            ok, frame = cap.read()
            if not ok:
                break
            step += 1
            if step % 10 != 0:
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, _ = rgb.shape
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect(mp_img)
            if not res.face_landmarks:
                continue
            lm = res.face_landmarks[0]
            xs = [p.x * w for p in lm]
            ys = [p.y * h for p in lm]
            x1, x2 = int(min(xs)), int(max(xs))
            y1, y2 = int(min(ys)), int(max(ys))
            px, py = int((x2 - x1) * 0.2), int((y2 - y1) * 0.2)
            crop = rgb[max(0, y1 - py):min(h, y2 + py), max(0, x1 - px):min(w, x2 + px)]
            if crop.size > 0:
                tensors.append(preprocess(Image.fromarray(crop)).unsqueeze(0).numpy())
    cap.release()
    return tensors


def main():
    print("1. Loading PyTorch L2CS-Net...")
    model = L2CS(num_bins=90).cpu()
    model.load_state_dict(load_file(WEIGHTS_PATH), strict=False)
    model.eval()

    dummy = torch.randn(1, 3, 448, 448)
    print(f"2. Exporting FP32 ONNX -> {ONNX_FP32_PATH}...")
    try:
        torch.onnx.export(
            model, dummy, ONNX_FP32_PATH,
            input_names=["input"], output_names=["yaw_logits", "pitch_logits"],
            opset_version=14, dynamo=False
        )
    except TypeError:
        torch.onnx.export(
            model, dummy, ONNX_FP32_PATH,
            input_names=["input"], output_names=["yaw_logits", "pitch_logits"],
            opset_version=14
        )

    print(f"3. Quantizing INT8 ONNX -> {ONNX_INT8_PATH}...")
    quantize_dynamic(ONNX_FP32_PATH, ONNX_INT8_PATH, weight_type=QuantType.QUInt8)

    fp32_mb = os.path.getsize(ONNX_FP32_PATH) / (1024 * 1024)
    int8_mb = os.path.getsize(ONNX_INT8_PATH) / (1024 * 1024)
    print(f"\nModel Sizes: FP32 = {fp32_mb:.1f} MB | INT8 = {int8_mb:.1f} MB")

    print("4. Testing accuracy & speed on recorded session face crops...")
    samples = get_sample_face_crops(max_samples=25)
    if not samples:
        samples = [np.random.randn(1, 3, 448, 448).astype(np.float32) for _ in range(10)]
        print("(Using synthetic frames — no video found in sessions/)")
    else:
        print(f"(Loaded {len(samples)} real face crops from sessions/)")

    sess_fp32 = ort.InferenceSession(ONNX_FP32_PATH, providers=["CPUExecutionProvider"])
    sess_int8 = ort.InferenceSession(ONNX_INT8_PATH, providers=["CPUExecutionProvider"])

    pt_times, fp32_times, int8_times = [], [], []
    fp32_diffs, int8_diffs = [], []

    for x_np in samples:
        x_pt = torch.from_numpy(x_np)

        t0 = time.perf_counter()
        with torch.no_grad():
            y_pt, p_pt = model(x_pt)
        pt_times.append((time.perf_counter() - t0) * 1000)
        yaw_pt, pitch_pt = logits_to_deg(y_pt.numpy(), p_pt.numpy())

        t0 = time.perf_counter()
        y_f, p_f = sess_fp32.run(None, {"input": x_np})
        fp32_times.append((time.perf_counter() - t0) * 1000)
        yaw_f, pitch_f = logits_to_deg(y_f, p_f)

        t0 = time.perf_counter()
        y_i, p_i = sess_int8.run(None, {"input": x_np})
        int8_times.append((time.perf_counter() - t0) * 1000)
        yaw_i, pitch_i = logits_to_deg(y_i, p_i)

        fp32_diffs.append(np.hypot(yaw_pt - yaw_f, pitch_pt - pitch_f))
        int8_diffs.append(np.hypot(yaw_pt - yaw_i, pitch_pt - pitch_i))

    print("\n=== PARITY & SPEED SUMMARY (CPU) ===")
    print(f"PyTorch FP32 : {np.mean(pt_times):.1f} ms/frame ({1000/np.mean(pt_times):.1f} FPS)")
    print(f"ONNX FP32    : {np.mean(fp32_times):.1f} ms/frame ({1000/np.mean(fp32_times):.1f} FPS) | Angle drift vs PyTorch = {np.mean(fp32_diffs):.4f} deg")
    print(f"ONNX INT8    : {np.mean(int8_times):.1f} ms/frame ({1000/np.mean(int8_times):.1f} FPS) | Angle drift vs PyTorch = {np.mean(int8_diffs):.4f} deg")


if __name__ == "__main__":
    main()