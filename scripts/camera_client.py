"""
camera_client.py - Latest-frame MJPEG client

Consumes an MJPEG stream and keeps only the most recent frame in memory,
making it easy for slow consumers (e.g. inference loops, periodic capture)
to always work with the latest frame rather than stale buffered frames.

A background thread continuously reads from cv2.VideoCapture and writes
the most recent frame into a slot protected by a lock. The main thread
calls read() to get the latest frame without blocking on the buffer.

Usage:
    from camera_client import CameraClient

    cam = CameraClient('http://127.0.0.1:8000/stream.mjpg')
    cam.start()
    try:
        while True:
            frame = cam.read()
            if frame is not None:
                # process frame
                ...
            time.sleep(10)
    finally:
        cam.stop()
"""

import cv2
import threading
import time
import logging

class CameraClient:
    """MJPEG stream client that always provides the latest frame."""

    def __init__(self, stream_url, reconnect_interval=3, max_reconnect=None):
        """
        Args:
            stream_url         : MJPEG stream URL (e.g. http://127.0.0.1:8000/stream.mjpg)
            reconnect_interval : Seconds to wait between reconnection attempts.
            max_reconnect      : Max reconnection attempts before giving up.
                                 None = retry forever.
        """
        self.stream_url         = stream_url
        self.reconnect_interval = reconnect_interval
        self.max_reconnect      = max_reconnect

        self._latest_frame = None
        self._frame_lock   = threading.Lock()
        self._stop_event   = threading.Event()
        self._thread       = None
        self._connected    = False

    def start(self, wait_first_frame=True, timeout=10):
        """
        Start the background reader thread.

        Args:
            wait_first_frame : Block until the first frame is received.
            timeout          : Max seconds to wait for the first frame.

        Returns:
            True if started and (optionally) the first frame received,
            False on timeout.
        """
        if self._thread is not None and self._thread.is_alive():
            return True

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

        if wait_first_frame:
            t0 = time.time()
            while time.time() - t0 < timeout:
                if self.read() is not None:
                    return True
                time.sleep(0.1)
            logging.warning(f"CameraClient: first frame not received within {timeout}s")
            return False
        return True

    def stop(self):
        """Signal the reader thread to stop and wait for it to exit."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
            self._thread = None

    def read(self):
        """
        Return the most recent frame as a numpy array (BGR), or None if no
        frame has been received yet.
        """
        with self._frame_lock:
            # Return a copy so the caller can modify it freely.
            return None if self._latest_frame is None else self._latest_frame.copy()

    def is_connected(self):
        """Return True if currently connected to the stream."""
        return self._connected

    def _reader_loop(self):
        """Background loop: connect to the stream and continuously read frames."""
        attempts = 0
        while not self._stop_event.is_set():
            cap = cv2.VideoCapture(self.stream_url)
            if not cap.isOpened():
                cap.release()
                attempts += 1
                logging.warning(f"CameraClient: failed to open stream (attempt {attempts})")
                if self.max_reconnect is not None and attempts >= self.max_reconnect:
                    logging.error("CameraClient: max reconnection attempts reached, giving up")
                    return
                time.sleep(self.reconnect_interval)
                continue

            logging.info(f"CameraClient: connected to {self.stream_url}")
            self._connected = True
            attempts = 0

            try:
                while not self._stop_event.is_set():
                    ret, frame = cap.read()
                    if not ret or frame is None:
                        logging.warning("CameraClient: read failed, reconnecting")
                        break
                    with self._frame_lock:
                        self._latest_frame = frame
            finally:
                self._connected = False
                cap.release()

            if not self._stop_event.is_set():
                time.sleep(self.reconnect_interval)
