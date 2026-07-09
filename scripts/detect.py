"""
detect.py - Cat identification monitor with Flask Web UI

Receives frames from catcamera MJPEG stream (port 8000).
Runs EdgeTPU inference via tflite-runtime + libedgetpu delegate.
Records video when target cat is detected.

Run with .venv (Python 3.11).

Web UI:
  http://raspberrypi.local:5000
"""

import cv2
import numpy as np
import time
import os
import threading
from datetime import datetime
from flask import Flask, Response, render_template_string, send_from_directory, jsonify
import tflite_runtime.interpreter as tflite
from PIL import Image

# ============================================================
# Settings
# ============================================================
BASE_DIR    = '/home/pi/cat_project'
MODEL_PATH  = os.path.join(BASE_DIR, 'models/cat_classifier_edgetpu.tflite')
LABELS_PATH = os.path.join(BASE_DIR, 'models/labels.txt')
SAVE_DIR    = os.path.join(BASE_DIR, 'recordings')
LOG_FILE    = os.path.join(BASE_DIR, 'logs/catmonitor.log')

# Camera stream URL (catcamera service on port 8000)
CAMERA_STREAM = 'http://127.0.0.1:8000/stream.mjpg'

# Label name of the cat to record (must match a label in labels.txt)
TARGET_CAT = 'cat1'

# Minimum confidence score to trigger recording
CONFIDENCE_THRESHOLD = 0.7

# Keep recording for this many seconds after the target cat disappears from frame
RECORD_SECONDS_AFTER = 5

# Model input size (must match training image size)
IMG_SIZE = (224, 224)

# Flask server port
FLASK_PORT = 5000

# ============================================================
# Global state shared between camera thread and Flask thread
# ============================================================
latest_frame      = None    # Most recent camera frame as JPEG bytes
latest_label      = '---'
latest_confidence = 0.0
is_recording      = False
frame_lock        = threading.Lock()

# ============================================================
# tflite-runtime helpers (replaces pycoral helpers)
# ============================================================
def load_labels(path):
    """Load label names from a text file (one label per line)."""
    with open(path, 'r') as f:
        return [line.strip() for line in f.readlines()]

def create_interpreter(model_path):
    """Create a tflite Interpreter with the EdgeTPU delegate loaded."""
    return tflite.Interpreter(
        model_path=model_path,
        experimental_delegates=[tflite.load_delegate('/usr/lib/aarch64-linux-gnu/libedgetpu.so.1')]
    )

def set_input(interpreter, image):
    """Set input tensor from a PIL image (uint8 input expected for quantized model)."""
    input_details = interpreter.get_input_details()[0]
    tensor = np.array(image, dtype=np.uint8)
    interpreter.set_tensor(input_details['index'], tensor[np.newaxis, ...])

def get_top1(interpreter):
    """Get top-1 (label_id, score) from the output tensor."""
    output_details = interpreter.get_output_details()[0]
    output = interpreter.get_tensor(output_details['index'])[0]
    top_id = int(np.argmax(output))
    # Dequantize if output is uint8 (typical for quantized EdgeTPU models)
    if output.dtype == np.uint8:
        scale, zero_point = output_details['quantization']
        score = float(output[top_id] - zero_point) * scale
    else:
        score = float(output[top_id])
    return top_id, score

# ============================================================
# Flask app and HTML template
# ============================================================
app = Flask(__name__)

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Cat Monitor</title>
  <style>
    body { font-family: sans-serif; background: #1a1a2e; color: #eee; text-align: center; margin: 0; padding: 20px; }
    h1 { color: #e94560; }
    img { width: 100%; max-width: 640px; border: 3px solid #e94560; border-radius: 8px; }
    .status { font-size: 1.4em; margin: 16px 0; }
    .recording { color: #ff4444; font-weight: bold; }
    .ok { color: #44ff88; }
    table { margin: 20px auto; border-collapse: collapse; width: 100%; max-width: 640px; }
    th { background: #e94560; padding: 8px; }
    td { padding: 8px; border-bottom: 1px solid #333; }
    a { color: #4ea8de; }
  </style>
  <script>
    setInterval(() => {
      fetch('/status')
        .then(r => r.json())
        .then(d => {
          document.getElementById('label').textContent = d.label;
          document.getElementById('confidence').textContent = (d.confidence * 100).toFixed(1) + '%';
          document.getElementById('rec').textContent = d.recording ? '* REC' : 'Waiting';
          document.getElementById('rec').className = d.recording ? 'recording' : 'ok';
        });
    }, 1000);
    setInterval(() => location.reload(), 30000);
  </script>
</head>
<body>
  <h1>Cat Monitor</h1>
  <img src="/video_feed" alt="live">
  <div class="status">
    Identifying: <strong id="label">---</strong>
    &nbsp;Confidence level: <strong id="confidence">--%</strong>
    &nbsp;<span id="rec" class="ok">Waiting</span>
  </div>
  <h2>Recorded file</h2>
  <table>
    <tr><th>Filename</th><th>Download</th></tr>
    {% for f in files %}
    <tr>
      <td>{{ f }}</td>
      <td><a href="/recordings/{{ f }}">==DL==</a></td>
    </tr>
    {% endfor %}
  </table>
</body>
</html>
'''

def generate_frames():
    """Generator that yields MJPEG frames for the /video_feed endpoint."""
    global latest_frame
    while True:
        with frame_lock:
            frame = latest_frame
        if frame is None:
            time.sleep(0.05)
            continue
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        time.sleep(0.05)

@app.route('/')
def index():
    files = sorted(os.listdir(SAVE_DIR), reverse=True) if os.path.exists(SAVE_DIR) else []
    files = [f for f in files if f.endswith('.avi')]
    return render_template_string(HTML_TEMPLATE, files=files)

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def status():
    return jsonify({
        'label':      latest_label,
        'confidence': latest_confidence,
        'recording':  is_recording
    })

@app.route('/recordings/<filename>')
def download(filename):
    return send_from_directory(SAVE_DIR, filename)

# ============================================================
# Human foot detection
# ============================================================
def is_likely_human_foot(frame):
    """Return True if the frame is dominated by skin-colored pixels."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 20, 70],    dtype=np.uint8)
    upper_skin = np.array([20, 150, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_skin, upper_skin)
    return (np.sum(mask > 0) / mask.size) > 0.4

# ============================================================
# Camera stream connection
# ============================================================
def open_camera_stream(max_retries=10, retry_interval=3):
    """Connect to the MJPEG stream from catcamera. Retry on failure."""
    for i in range(max_retries):
        cap = cv2.VideoCapture(CAMERA_STREAM)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                print(f"Connected to camera stream: {CAMERA_STREAM}")
                return cap
            cap.release()
        print(f"Failed to open stream (attempt {i+1}/{max_retries})")
        time.sleep(retry_interval)
    return None

# ============================================================
# Camera and inference loop
# ============================================================
def camera_loop():
    global latest_frame, latest_label, latest_confidence, is_recording

    labels      = load_labels(LABELS_PATH)
    interpreter = create_interpreter(MODEL_PATH)
    interpreter.allocate_tensors()

    cap = open_camera_stream()
    if cap is None:
        print("Failed to connect to camera stream")
        return

    out           = None
    last_cat_time = 0
    os.makedirs(SAVE_DIR, exist_ok=True)

    print("Start camera loop")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None:
            print("Failed to retrieve frame; reconnecting")
            cap.release()
            cap = open_camera_stream()
            if cap is None:
                return
            continue

        # Skip frames that appear to be only a human foot
        if is_likely_human_foot(frame):
            latest_label      = 'Human (skip)'
            latest_confidence = 0.0
            _, jpeg = cv2.imencode('.jpg', frame)
            with frame_lock:
                latest_frame = jpeg.tobytes()
            continue

        # Run inference
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        img = img.resize(IMG_SIZE)
        set_input(interpreter, img)
        interpreter.invoke()
        label_id, confidence = get_top1(interpreter)
        label = labels[label_id] if label_id < len(labels) else str(label_id)

        latest_label      = label
        latest_confidence = confidence

        # Start or extend recording when target cat is detected
        if label == TARGET_CAT and confidence >= CONFIDENCE_THRESHOLD:
            last_cat_time = time.time()
            if not is_recording:
                timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
                filename  = os.path.join(SAVE_DIR, f'{TARGET_CAT}_{timestamp}.avi')
                fourcc    = cv2.VideoWriter_fourcc(*'XVID')
                out       = cv2.VideoWriter(filename, fourcc, 20.0, (640, 480))
                is_recording = True
                print(f"Start recording: {filename}")

        if is_recording:
            out.write(frame)
            if time.time() - last_cat_time > RECORD_SECONDS_AFTER:
                out.release()
                out          = None
                is_recording = False
                print("Stop recording")

        _, jpeg = cv2.imencode('.jpg', frame)
        with frame_lock:
            latest_frame = jpeg.tobytes()

    cap.release()

# ============================================================
# Entry point
# ============================================================
if __name__ == '__main__':
    os.makedirs(os.path.join(BASE_DIR, 'logs'), exist_ok=True)
    cam_thread = threading.Thread(target=camera_loop, daemon=True)
    cam_thread.start()
    app.run(host='0.0.0.0', port=FLASK_PORT, threaded=True)
