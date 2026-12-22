import os
import time
import urllib.request
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from safetensors.torch import load_file
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# 1. Define L2CS-Net (ResNet-50 backbone + 90-bin yaw/pitch heads)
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

# 2. Download pre-trained weights (one-time ~90 MB download)
WEIGHTS_PATH = "l2cs_gaze360_resnet50.safetensors"
WEIGHTS_URL = "https://huggingface.co/py-feat/l2cs/resolve/main/l2cs_gaze360_resnet50.safetensors"

if not os.path.exists(WEIGHTS_PATH):
    print("Downloading L2CS-Net weights (~90 MB)...")
    urllib.request.urlretrieve(WEIGHTS_URL, WEIGHTS_PATH)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = L2CS(num_bins=90).to(device)
model.load_state_dict(load_file(WEIGHTS_PATH), strict=False)
model.eval()

idx_tensor = torch.arange(90, dtype=torch.float32, device=device)
preprocess = transforms.Compose([
    transforms.Resize((448, 448)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# 3. MediaPipe FaceLandmarker + Webcam loop
options = vision.FaceLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path="face_landmarker.task"),
    running_mode=vision.RunningMode.VIDEO,
    num_faces=1
)

cap = cv2.VideoCapture(2)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
last_ts = -1

with vision.FaceLandmarker.create_from_options(options) as landmarker:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        h, w, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts = int(time.monotonic() * 1000)
        ts = ts if ts > last_ts else last_ts + 1
        last_ts = ts

        result = landmarker.detect_for_video(mp_image, ts)

        if result.face_landmarks:
            lm = result.face_landmarks[0]

            # Eye midpoint (gaze origin)
            mid_x = int((lm[33].x + lm[133].x + lm[362].x + lm[263].x) / 4 * w)
            mid_y = int((lm[33].y + lm[133].y + lm[362].y + lm[263].y) / 4 * h)

            # Face bounding box with 20% padding
            xs = [p.x * w for p in lm]
            ys = [p.y * h for p in lm]
            x1, x2 = int(min(xs)), int(max(xs))
            y1, y2 = int(min(ys)), int(max(ys))
            pad_x, pad_y = int((x2 - x1) * 0.2), int((y2 - y1) * 0.2)
            x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
            x2, y2 = min(w, x2 + pad_x), min(h, y2 + pad_y)

            face_crop = rgb[y1:y2, x1:x2]
            if face_crop.size > 0:
                inp = preprocess(Image.fromarray(face_crop)).unsqueeze(0).to(device)
                with torch.no_grad():
                    yaw_logits, pitch_logits = model(inp)
                    yaw_deg = (torch.sum(F.softmax(yaw_logits, dim=1) * idx_tensor, dim=1) * 4 - 180).item()
                    pitch_deg = (torch.sum(F.softmax(pitch_logits, dim=1) * idx_tensor, dim=1) * 4 - 180).item()

                # Draw gaze vector from eye midpoint
                yaw_r, pitch_r = np.radians(yaw_deg), np.radians(pitch_deg)
                dx = int(-120 * np.sin(yaw_r) * np.cos(pitch_r))
                dy = int(-120 * np.sin(pitch_r))

                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 1)
                cv2.arrowedLine(frame, (mid_x, mid_y), (mid_x + dx, mid_y + dy), (0, 0, 255), 2, tipLength=0.2)
                cv2.circle(frame, (mid_x, mid_y), 4, (0, 255, 0), -1)
                cv2.putText(frame, f"Yaw: {yaw_deg:.1f}  Pitch: {pitch_deg:.1f}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

        cv2.imshow("L2CS-Net Live Gaze (Press Q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()