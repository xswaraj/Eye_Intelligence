# Raspberry Pi + AI Camera Setup (DART Lab)

1. Install Raspberry Pi AI Camera drivers & OpenCV:
   sudo apt update && sudo apt install -y imx500-all python3-picamera2 python3-opencv

2. Create a Python environment that can see Picamera2:
   python3 -m venv --system-site-packages venv
   source venv/bin/activate
   pip install -r raspberry_pi/requirements_pi.txt

3. Copy l2cs_gaze360_resnet50.onnx and face_landmarker.task into the main Eye_Intelligence folder.

4. Run from the main Eye_Intelligence folder:
   python raspberry_pi/pi_gaze_live.py --camera picamera2
