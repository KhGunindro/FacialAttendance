import cv2
import threading

class VideoCapture:
    """
    Continuously captures frames from a GStreamer pipeline
    and stores the latest frame in memory.
    """

    def __init__(self, gst_pipeline: str):
        self.pipeline = gst_pipeline
        self.cap = None
        self.frame = None
        self.lock = threading.Lock()
        self.running = False

    def start(self):
        """Start the capture thread."""
        self.cap = cv2.VideoCapture(self.pipeline, cv2.CAP_GSTREAMER)

        if not self.cap.isOpened():
            raise RuntimeError("Failed to open GStreamer pipeline")

        self.running = True
        threading.Thread(target=self._capture_loop, daemon=True).start()

    def _capture_loop(self):
        """Internal loop that continuously reads frames."""
        while self.running:
            ret, frame = self.cap.read()
            if not ret:
                continue

            with self.lock:
                self.frame = frame

    def get_frame(self):
        """Return the latest frame (thread-safe)."""
        with self.lock:
            if self.frame is None:
                return None
            return self.frame.copy()
