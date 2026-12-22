import os
import csv
import time
import cv2
import numpy as np

# Display & Camera Config (16:10 + HP w100)
SCREEN_W, SCREEN_H = 1920, 1200
CAM_INDEX = 0
REQ_W, REQ_H = 1280, 720
TARGET_FPS = 30

# Timing per dot (seconds)
SETTLE_SEC = 0.7   # Ignore saccade while shifting gaze to new dot
RECORD_SEC = 2.0   # Record steady fixation frames

# 9-point grid (10%, 50%, 90% margins)
XS = [int(SCREEN_W * f) for f in (0.10, 0.50, 0.90)]
YS = [int(SCREEN_H * f) for f in (0.10, 0.50, 0.90)]
GRID_9 = [(x, y) for y in YS for x in XS]
TEST_ORDER = [4, 0, 8, 2, 6, 1, 7, 3, 5]


def build_canvas(dot_xy, label, progress_text, color=(0, 255, 0)):
    canvas = np.full((SCREEN_H, SCREEN_W, 3), 25, dtype=np.uint8)
    cv2.putText(canvas, label, (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
    cv2.putText(canvas, progress_text, (SCREEN_W - 360, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
    cv2.circle(canvas, dot_xy, 22, color, -1)
    cv2.circle(canvas, dot_xy, 5, (255, 255, 255), -1)
    return canvas


def open_hd_camera(idx):
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, REQ_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, REQ_H)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FPS, TARGET_FPS)
    while True:
        _r, _f = cap.read()
        if _r and _f is not None:
            _v = cv2.flip(_f, 1)
            cv2.putText(_v, 'CHECK FRAMING & LIGHTING - Press SPACE to start', (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.imshow('Webcam Preview', _v)
        _k = cv2.waitKey(1) & 0xFF
        if _k in (32, 13):
            cv2.destroyWindow('Webcam Preview')
            break
        elif _k in (27, ord('q')):
            cap.release(); cv2.destroyAllWindows(); raise SystemExit('Cancelled')
    return cap


def main():
    tag = input("Enter condition tag (e.g., top_bright_noglasses): ").strip()
    if not tag:
        print("Aborted: empty tag.")
        return

    out_dir = os.path.join("sessions", tag)
    os.makedirs(out_dir, exist_ok=True)
    video_path = os.path.join(out_dir, "video.avi")
    meta_path = os.path.join(out_dir, "frames.csv")

    cap = open_hd_camera(CAM_INDEX)
    if not cap.isOpened():
        print(f"ERROR: Could not open HP w100 on index {CAM_INDEX}.")
        return

    # Warm up sensor and read back exact negotiated resolution
    for _ in range(15):
        ret, frame = cap.read()
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Camera active: {actual_w}x{actual_h} -> Saving to {out_dir}")

    win_name = "Eye_Intelligence_Capture"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(win_name, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    # Large 960x720 centered preview to check framing at 60 cm before starting
    pip_h = 720
    pip_w = int(pip_h * actual_w / max(actual_h, 1))
    px = (SCREEN_W - pip_w) // 2
    py = (SCREEN_H - pip_h) // 2 + 30
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        canvas = np.full((SCREEN_H, SCREEN_W, 3), 25, dtype=np.uint8)
        cv2.putText(canvas, f"[{tag}] {actual_w}x{actual_h} (60 cm) -> SPACE to start | ESC to quit", (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
        cv2.putText(canvas, "PREVIEW", (SCREEN_W - 220, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
        pip = cv2.resize(frame, (pip_w, pip_h))
        canvas[py : py + pip_h, px : px + pip_w] = pip
        cv2.circle(canvas, (SCREEN_W // 2, py + pip_h // 2), 8, (0, 200, 255), 2)
        cv2.imshow(win_name, canvas)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            cap.release()
            cv2.destroyAllWindows()
            return
        elif key == 32:
            break

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(video_path, fourcc, TARGET_FPS, (actual_w, actual_h))

    phases = [
        ("calib", GRID_9, (0, 215, 255)),
        ("test", [GRID_9[i] for i in TEST_ORDER], (0, 255, 0)),
    ]

    frame_idx = 0
    with open(meta_path, "w", newline="") as f:
        csv_writer = csv.writer(f)
        csv_writer.writerow(["frame_idx", "timestamp_ms", "phase", "point_id", "target_x", "target_y", "screen_w", "screen_h"])

        for phase_name, points, color in phases:
            for pt_idx, (tx, ty) in enumerate(points):
                # Settle phase (eyes saccade to new target; not written to disk)
                t0 = time.perf_counter()
                while (time.perf_counter() - t0) < SETTLE_SEC:
                    cap.read()
                    canvas = build_canvas(
                        (tx, ty),
                        f"{phase_name.upper()} - Look at dot (settling...)",
                        f"Point {pt_idx + 1}/{len(points)}",
                        color=color,
                    )
                    cv2.imshow(win_name, canvas)
                    if (cv2.waitKey(1) & 0xFF) == 27:
                        writer.release()
                        cap.release()
                        cv2.destroyAllWindows()
                        return

                # Steady fixation recording phase
                t1 = time.perf_counter()
                while (time.perf_counter() - t1) < RECORD_SEC:
                    ret, frame = cap.read()
                    if not ret:
                        continue
                    ts_ms = int(time.perf_counter() * 1000)
                    writer.write(frame)
                    csv_writer.writerow([frame_idx, ts_ms, phase_name, pt_idx, tx, ty, SCREEN_W, SCREEN_H])
                    frame_idx += 1

                    canvas = build_canvas(
                        (tx, ty),
                        f"{phase_name.upper()} - Hold steady gaze",
                        f"Point {pt_idx + 1}/{len(points)}",
                        color=color,
                    )
                    cv2.imshow(win_name, canvas)
                    if (cv2.waitKey(1) & 0xFF) == 27:
                        writer.release()
                        cap.release()
                        cv2.destroyAllWindows()
                        return

    writer.release()
    cap.release()
    cv2.destroyAllWindows()
    print(f"Done! Saved {frame_idx} frames to {out_dir}")


if __name__ == "__main__":
    main()
