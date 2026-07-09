"""
catcamera.py - Centralized camera server

Provides a single point of camera access for all consumers (catcollect, catmonitor).
Serves an MJPEG stream over HTTP that other processes can consume via cv2.VideoCapture.

Run with system Python 3.13 (uses system picamera2).
Do NOT run with .venv (3.11), which does not have picamera2.

Endpoints:
  GET /              -> HTML live preview page (for camera alignment check)
  GET /stream.mjpg   -> MJPEG stream (consumed by catcollect/catmonitor)
  GET /snapshot.jpg  -> Single JPEG frame
"""

import io
import time
import threading
import logging
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from picamera2 import Picamera2
from picamera2.encoders import JpegEncoder
from picamera2.outputs import FileOutput
from PIL import Image

# ============================================================
# Settings
# ============================================================
HOST          = '0.0.0.0'   # Bind to all interfaces so other devices can preview
PORT          = 8000
CAPTURE_SIZE  = (640, 480)
JPEG_QUALITY  = 85
FRAME_RATE    = 10           # Approximate FPS for the MJPEG stream
LOG_FILE      = '/home/pi/cat_project/logs/catcamera.log'

# ============================================================
# Logging
# ============================================================
import os
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format='%(asctime)s %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# ============================================================
# Shared latest frame buffer (thread-safe)
# ============================================================
latest_jpeg = None
frame_lock  = threading.Lock()
frame_event = threading.Event()  # Signals when a new frame is available

# ============================================================
# Camera capture thread
# ============================================================
def camera_thread():
    """Continuously capture frames and update the shared buffer."""
    global latest_jpeg

    picam = Picamera2()
    config = picam.create_video_configuration(
        main={"size": CAPTURE_SIZE, "format": "RGB888"}
    )
    picam.configure(config)
    picam.start()
    time.sleep(1)
    logging.info(f"Camera started: {CAPTURE_SIZE}")

    interval = 1.0 / FRAME_RATE

    try:
        while True:
            t0 = time.time()
            frame = picam.capture_array()  # RGB numpy array

            # Encode to JPEG using PIL (picamera2's recommended path)
            img = Image.fromarray(frame)
            buf = io.BytesIO()
            img.save(buf, format='JPEG', quality=JPEG_QUALITY)
            jpeg_bytes = buf.getvalue()

            with frame_lock:
                latest_jpeg = jpeg_bytes
            frame_event.set()
            frame_event.clear()

            elapsed = time.time() - t0
            time.sleep(max(0, interval - elapsed))
    finally:
        picam.stop()
        logging.info("Camera stopped")

# ============================================================
# HTML for live preview page
# ============================================================
PREVIEW_HTML = b'''<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Cat Camera Preview</title>
<style>
  body { font-family: sans-serif; background: #111; color: #eee; text-align: center; margin: 0; padding: 20px; }
  h1 { color: #c8633a; }
  img { max-width: 100%; border: 3px solid #c8633a; border-radius: 8px; }
  .info { color: #888; font-size: 0.85em; margin-top: 16px; }
</style>
</head>
<body>
  <h1>Cat Camera - Live Preview</h1>
  <img src="/stream.mjpg" alt="live stream">
  <div class="info">
    Stream: <code>/stream.mjpg</code>&nbsp;|&nbsp;Snapshot: <code>/snapshot.jpg</code>
  </div>
</body>
</html>
'''

# ============================================================
# HTTP request handler
# ============================================================
class CameraHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/' or self.path == '/index.html':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.send_header('Content-Length', str(len(PREVIEW_HTML)))
            self.end_headers()
            self.wfile.write(PREVIEW_HTML)

        elif self.path == '/stream.mjpg':
            self.send_response(200)
            self.send_header('Cache-Control', 'no-cache, private')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=FRAME')
            self.end_headers()
            try:
                while True:
                    frame_event.wait(timeout=2)
                    with frame_lock:
                        jpeg = latest_jpeg
                    if jpeg is None:
                        time.sleep(0.1)
                        continue
                    self.wfile.write(b'--FRAME\r\n')
                    self.send_header('Content-Type', 'image/jpeg')
                    self.send_header('Content-Length', str(len(jpeg)))
                    self.end_headers()
                    self.wfile.write(jpeg)
                    self.wfile.write(b'\r\n')
            except (BrokenPipeError, ConnectionResetError):
                pass

        elif self.path == '/snapshot.jpg':
            with frame_lock:
                jpeg = latest_jpeg
            if jpeg is None:
                self.send_error(503, 'No frame available yet')
                return
            self.send_response(200)
            self.send_header('Content-Type', 'image/jpeg')
            self.send_header('Content-Length', str(len(jpeg)))
            self.end_headers()
            self.wfile.write(jpeg)

        else:
            self.send_error(404)

    def log_message(self, format, *args):
        # Suppress default request logging to keep the log file clean
        pass

# ============================================================
# Entry point
# ============================================================
def main():
    # Start camera capture in a background thread
    t = threading.Thread(target=camera_thread, daemon=True)
    t.start()

    # Wait for the first frame
    print(f"Starting catcamera on {HOST}:{PORT}")
    logging.info(f"Starting HTTP server on {HOST}:{PORT}")
    server = ThreadingHTTPServer((HOST, PORT), CameraHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Shutting down")
    finally:
        server.shutdown()

if __name__ == '__main__':
    main()
