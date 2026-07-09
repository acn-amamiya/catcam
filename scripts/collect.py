"""
collect.py - Dataset image collector for cat identification

Two purposes:
  1. Motion-triggered capture : Save images when motion is detected (short interval)
                                to capture cats in various lighting conditions.
  2. Periodic capture         : Save one image per hour regardless of motion
                                to record lighting changes throughout the day.

Camera frames are received via MJPEG stream from catcamera (running on port 8000).
Uses camera_client.CameraClient to always work with the latest frame, avoiding
stale buffered frames that would cause motion detection to miss real movement.

Run with .venv (Python 3.11).

Output:
  dataset/unknown/YYYYMMDD_HHMMSS.jpg    Training image (224x224)
  dataset/preview/YYYYMMDD_HHMMSS.jpg    Preview image (480x360)
"""

import cv2
import numpy as np
import os
import time
import logging
from datetime import datetime
from camera_client import CameraClient

# ============================================================
# Settings
# ============================================================
BASE_DIR        = '/home/pi/cat_project'
TRAIN_DIR       = os.path.join(BASE_DIR, 'dataset/unknown')
PREVIEW_DIR     = os.path.join(BASE_DIR, 'dataset/_preview/unknown')
LOG_FILE        = os.path.join(BASE_DIR, 'logs/collect.log')

# Camera stream URL (catcamera service on port 8000)
CAMERA_STREAM   = 'http://127.0.0.1:8000/stream.mjpg'

# Motion-triggered capture settings
MOTION_INTERVAL_SEC = 10          # Capture interval for motion detection (seconds)
TRAIN_SIZE          = (224, 224)  # Training image size
PREVIEW_SIZE        = (480, 360)  # Preview image size (higher quality for visual review)
MOTION_ROI_SIZE     = 224         # Region of interest for motion detection (center crop)
JPEG_QUALITY        = 85
MOT_THRESHOLD       = 25          # Frame difference threshold (0-255)
MOT_MIN_AREA        = 500         # Minimum contour area to trigger motion (pixels)
MOTION_COOLDOWN_SEC = 5           # Minimum interval between motion saves (seconds)

# Periodic capture settings (for lighting change recording)
PERIODIC_INTERVAL_SEC = 3600      # Save one image per hour regardless of motion

# ============================================================
# Logging
# ============================================================
os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
logging.basicConfig(
    filename=LOG_FILE,
    level=logging.INFO,
    format='%(asctime)s %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# ============================================================
# Image helpers
# ============================================================
def center_crop(frame_bgr, size):
    """Crop a (size x size) region from the center of the frame."""
    h, w = frame_bgr.shape[:2]
    cw, ch = size, size
    x = max(0, (w - cw) // 2)
    y = max(0, (h - ch) // 2)
    return frame_bgr[y:y+ch, x:x+cw]

# ============================================================
# Motion detection
# ============================================================
def detect_motion(frame1, frame2):
    """Detect motion based on frame difference within the center ROI.

    The ROI matches the training image area (center crop), so we ignore
    movement outside the area we actually train on (curtains, edges, etc).
    """
    # Restrict to center ROI matching the training crop area
    roi1 = center_crop(frame1, MOTION_ROI_SIZE)
    roi2 = center_crop(frame2, MOTION_ROI_SIZE)

    gray1 = cv2.cvtColor(roi1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(roi2, cv2.COLOR_BGR2GRAY)
    diff  = cv2.absdiff(gray1, gray2)
    _, thresh = cv2.threshold(diff, MOT_THRESHOLD, 255, cv2.THRESH_BINARY)
    thresh = cv2.dilate(thresh, None, iterations=2)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        if cv2.contourArea(c) >= MOT_MIN_AREA:
            return True
    return False

# ============================================================
# Image save (both training and preview sizes)
# ============================================================
def save_image_pair(frame_bgr, reason):
    """Save the frame in both training and preview sizes."""
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

    # Training image: 224x224 center crop (no scaling, preserves pixel detail)
    train_path = os.path.join(TRAIN_DIR, f'{timestamp}.jpg')
    train_img  = center_crop(frame_bgr, TRAIN_SIZE[0])
    cv2.imwrite(train_path, train_img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

    # Preview image: full-frame resize for visual review
    preview_path = os.path.join(PREVIEW_DIR, f'{timestamp}.jpg')
    preview_img  = cv2.resize(frame_bgr, PREVIEW_SIZE, interpolation=cv2.INTER_AREA)
    cv2.imwrite(preview_path, preview_img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])

    logging.info(f"Saved [{reason}]: {timestamp}.jpg (train+preview)")
    print(f"Saved [{reason}]: {timestamp}.jpg")
    return timestamp

# ============================================================
# Main loop
# ============================================================
def main():
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(PREVIEW_DIR, exist_ok=True)

    cam = CameraClient(CAMERA_STREAM)
    if not cam.start(wait_first_frame=True, timeout=15):
        logging.error("Failed to receive first frame from camera stream")
        print("Failed to receive first frame from camera stream")
        return

    logging.info("Collection script started")
    logging.info(f"  Motion interval  : {MOTION_INTERVAL_SEC}s")
    logging.info(f"  Periodic interval: {PERIODIC_INTERVAL_SEC}s ({PERIODIC_INTERVAL_SEC//3600}h)")
    print("Collection script started")
    print(f"  Motion detection : every {MOTION_INTERVAL_SEC}s")
    print(f"  Periodic save    : every {PERIODIC_INTERVAL_SEC//3600}h")

    prev_frame          = None
    last_motion_save    = 0.0
    last_periodic_save  = 0.0

    try:
        while True:
            loop_start = time.time()

            frame = cam.read()
            if frame is None:
                logging.warning("No frame available")
                time.sleep(2)
                continue

            now = time.time()

            # --------------------------------------------------
            # Purpose 1: Periodic save (lighting change record)
            # --------------------------------------------------
            if now - last_periodic_save >= PERIODIC_INTERVAL_SEC:
                save_image_pair(frame, 'periodic')
                last_periodic_save = now
                prev_frame = frame.copy()
                elapsed = time.time() - loop_start
                time.sleep(max(0, MOTION_INTERVAL_SEC - elapsed))
                continue

            # --------------------------------------------------
            # Purpose 2: Motion-triggered save (cat capture)
            # --------------------------------------------------
            if prev_frame is not None:
                if detect_motion(prev_frame, frame):
                    if now - last_motion_save >= MOTION_COOLDOWN_SEC:
                        save_image_pair(frame, 'motion')
                        last_motion_save = now
                    else:
                        logging.info("Motion detected but cooldown active -> skip")
                        print("Motion detected (cooldown) -> skip")
                else:
                    logging.info("No motion -> skip")
                    print("No motion -> skip")

            prev_frame = frame.copy()

            elapsed = time.time() - loop_start
            time.sleep(max(0, MOTION_INTERVAL_SEC - elapsed))
    finally:
        cam.stop()

if __name__ == '__main__':
    main()
