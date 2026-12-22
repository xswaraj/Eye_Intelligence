import argparse
import os
import time
import cv2
import numpy as np
import onnxruntime as ort
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

ONNX_PATH = "l2cs_gaze360_resnet50.onnx"
LANDMARKER_PATH = "face_landmarker.task"

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
BINS = np.arange(90, dtype=np.float32)


class FastGazeEstimator:
    def __init__(self, onnx_path=ONNX_PATH):
        if not os.path.exists(onnx_path):
            raise FileNotFoundError(f"Missing {onnx_path}. Run export_onnx.py first.")
        self.session = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.calib_x = None
        self.calib_y = None

    def preprocess(self, face_rgb):
        resized = cv2.resize(face_rgb, (448, 448), interpolation=cv2.INTER_LINEAR)
        img = resized.astype(np.float32) / 255.0
        img = (img - MEAN) / STD
        img = np.transpose(img, (2, 0, 1))[None, ...]  # (1, 3, 448, 448)
        return np.ascontiguousarray(img)

    def predict_angles(self, face_rgb):
        inp = self.preprocess(face_rgb)
        yaw_l, pitch_l = self.session.run(None, {self.input_name: inp})

        yaw_p = np.exp(yaw_l - np.max(yaw_l, axis=1, keepdims=True))
        yaw_p /= np.sum(yaw_p, axis=1, keepdims=True)
        pitch_p = np.exp(pitch_l - np.max(pitch_l, axis=1, keepdims=True))
        pitch_p /= np.sum(pitch_p, axis=1, keepdims=True)

        yaw_deg = float(np.sum(yaw_p * BINS) * 4.0 - 180.0)
        pitch_deg = float(np.sum(pitch_p * BINS) * 4.0 - 180.0)
        return yaw_deg, pitch_deg

    def fit_calibration(self, angles_xy, targets_xy):
        X = np.array(angles_xy, dtype=np.float32)
        Y = np.array(targets_xy, dtype=np.float32)
        self.calib_x = make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=5.0))
        self.calib_y = make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=5.0))
        self.calib_x.fit(X, Y[:, 0])
        self.calib_y.fit(X, Y[:, 1])

    def predict_screen(self, yaw_deg, pitch_deg):
        if self.calib_x is None:
            return None
        feat = np.array([[yaw_deg, pitch_deg]], dtype=np.float32)
        gx = int(self.calib_x.predict(feat)[0])
        gy = int(self.calib_y.predict(feat)[0])
        return gx, gy


class FaceBoxDetector:
    """Uses MediaPipe on laptop/Pi CPU (swappable with IMX500 NPU metadata on Pi AI Camera)."""

    def __init__(self, model_path=LANDMARKER_PATH):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        self.mp = mp
        options = vision.FaceLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            num_faces=1,
        )
        self.landmarker = vision.FaceLandmarker.create_from_options(options)

    def get_face_box(self, frame_rgb):
        h, w, _ = frame_rgb.shape
        mp_img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=frame_rgb)
        res = self.landmarker.detect(mp_img)
        if not res.face_landmarks:
            return None
        lm = res.face_landmarks[0]
        xs = [p.x * w for p in lm]
        ys = [p.y * h for p in lm]
        x1, x2 = int(min(xs)), int(max(xs))
        y1, y2 = int(min(ys)), int(max(ys))
        px, py = int((x2 - x1) * 0.2), int((y2 - y1) * 0.2)
        return (max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py))


class CameraStream:
    def __init__(self, mode="webcam", width=1280, height=720, cam_index=0):
        self.mode = mode
        if mode == "picamera2":
            from picamera2 import Picamera2

            self.picam2 = Picamera2()
            cfg = self.picam2.create_preview_configuration(
                main={"size": (width, height), "format": "RGB888"}
            )
            self.picam2.configure(cfg)
            self.picam2.start()
        else:
            # CAP_DSHOW prevents black/stalled feeds on many Windows webcams
            self.cap = (
                cv2.VideoCapture(cam_index, cv2.CAP_DSHOW)
                if os.name == "nt"
                else cv2.VideoCapture(cam_index)
            )
            if not self.cap.isOpened():
                self.cap = cv2.VideoCapture(cam_index)
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            if not self.cap.isOpened():
                raise RuntimeError(f"Could not open webcam index {cam_index}.")

    def read_rgb(self):
        if self.mode == "picamera2":
            frame = self.picam2.capture_array()
            return True, frame
        ok, bgr = self.cap.read()
        if not ok:
            return False, None
        return True, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def release(self):
        if self.mode == "picamera2":
            self.picam2.stop()
        else:
            self.cap.release()


def run_calibration(cam, detector, gaze, win_name, screen_w=1280, screen_h=720):
    xs = [int(screen_w * r) for r in (0.12, 0.50, 0.88)]
    ys = [int(screen_h * r) for r in (0.15, 0.50, 0.85)]
    targets = [(x, y) for y in ys for x in xs]

    preview_w, preview_h = 240, 135
    angles_list, targets_list = [], []
    failed_reads = 0

    for idx, (tx, ty) in enumerate(targets):
        t_start = time.time()
        collected = 0
        while collected < 15:
            ok, rgb = cam.read_rgb()
            canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
            cv2.circle(canvas, (tx, ty), 18, (0, 220, 255), -1)
            cv2.circle(canvas, (tx, ty), 5, (0, 0, 0), -1)
            cv2.putText(
                canvas,
                f"Look at dot {idx + 1}/9 ({collected}/15) - ESC to quit",
                (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (220, 220, 220),
                2,
            )

            if not ok:
                failed_reads += 1
                cv2.putText(
                    canvas,
                    f"CAMERA READ FAILED ({failed_reads}/30)",
                    (30, 85),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2,
                )
                cv2.imshow(win_name, canvas)
                if (cv2.waitKey(10) & 0xFF == 27) or failed_reads >= 30:
                    print("Camera stopped returning frames. Close other camera apps or try cam_index=1.")
                    return False
                continue

            failed_reads = 0
            small_bgr = cv2.cvtColor(cv2.resize(rgb, (preview_w, preview_h)), cv2.COLOR_RGB2BGR)
            brightness = float(small_bgr.mean())

            box = None
            if time.time() - t_start >= 0.5:
                box = detector.get_face_box(rgb)
                if box is not None:
                    x1, y1, x2, y2 = box
                    sx, sy = preview_w / rgb.shape[1], preview_h / rgb.shape[0]
                    cv2.rectangle(
                        small_bgr,
                        (int(x1 * sx), int(y1 * sy)),
                        (int(x2 * sx), int(y2 * sy)),
                        (0, 255, 0),
                        2,
                    )
                    crop = rgb[y1:y2, x1:x2]
                    if crop.size > 0:
                        yaw, pitch = gaze.predict_angles(crop)
                        angles_list.append((yaw, pitch))
                        targets_list.append((tx, ty))
                        collected += 1
                else:
                    msg = (
                        f"FRAME TOO DARK (brightness={brightness:.0f}) - check light/shutter"
                        if brightness < 15
                        else "NO FACE DETECTED - center face / add light"
                    )
                    cv2.putText(
                        canvas,
                        msg,
                        (30, 85),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.75,
                        (0, 0, 255),
                        2,
                    )
            else:
                cv2.putText(
                    canvas,
                    "Settling gaze...",
                    (30, 85),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (180, 180, 180),
                    2,
                )

            canvas[
                screen_h - preview_h - 15 : screen_h - 15,
                screen_w - preview_w - 15 : screen_w - 15,
            ] = small_bgr

            cv2.imshow(win_name, canvas)
            if cv2.waitKey(1) & 0xFF == 27:
                return False

    gaze.fit_calibration(angles_list, targets_list)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera", choices=["webcam", "picamera2"], default="webcam")
    args = parser.parse_args()

    win_name = "Eye_Intelligence (ONNX Pi-Ready)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)

    cam = CameraStream(mode=args.camera)
    detector = FaceBoxDetector()
    gaze = FastGazeEstimator()

    print("Starting 9-point calibration...")
    if not run_calibration(cam, detector, gaze, win_name):
        cam.release()
        cv2.destroyAllWindows()
        return

    print("Calibration done! Tracking live (press Q to quit, C to recalibrate)...")
    while True:
        t0 = time.perf_counter()
        ok, rgb = cam.read_rgb()
        if not ok:
            break

        disp = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        box = detector.get_face_box(rgb)
        if box is not None:
            x1, y1, x2, y2 = box
            cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 255, 0), 2)
            crop = rgb[y1:y2, x1:x2]
            if crop.size > 0:
                yaw, pitch = gaze.predict_angles(crop)
                pt = gaze.predict_screen(yaw, pitch)
                if pt is not None:
                    gx = int(np.clip(pt[0], 0, disp.shape[1] - 1))
                    gy = int(np.clip(pt[1], 0, disp.shape[0] - 1))
                    cv2.circle(disp, (gx, gy), 16, (0, 0, 255), -1)
                    cv2.putText(
                        disp,
                        f"Yaw:{yaw:+.1f} Pitch:{pitch:+.1f}",
                        (x1, max(25, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 0),
                        2,
                    )

        fps = 1.0 / max(1e-6, time.perf_counter() - t0)
        cv2.putText(disp, f"ONNX FPS: {fps:.1f} | Q: Quit | C: Recalibrate", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.imshow(win_name, disp)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("c"):
            run_calibration(cam, detector, gaze, win_name)

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
