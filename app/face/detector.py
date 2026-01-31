import cv2
import threading
import time


class FaceDetector:
    """
    Stable face detector using OpenCV DNN SSD (ResNet-10).
    """

    def __init__(self, model_path: str, config_path: str, conf_threshold=0.5):
        self.net = cv2.dnn.readNetFromCaffe(
            config_path,
            model_path
        )

        self.conf_threshold = conf_threshold
        self.latest_boxes = []
        self.lock = threading.Lock()
        self.running = False

    def start(self, video_capture):
        self.running = True
        threading.Thread(
            target=self._loop,
            args=(video_capture,),
            daemon=True
        ).start()

    def _loop(self, video_capture):
        while self.running:
            frame = video_capture.get_frame()
            if frame is None:
                time.sleep(0.01)
                continue

            h, w = frame.shape[:2]

            blob = cv2.dnn.blobFromImage(
                frame,
                scalefactor=1.0,
                size=(300, 300),
                mean=(104.0, 177.0, 123.0),
                swapRB=False,
                crop=False
            )

            self.net.setInput(blob)
            detections = self.net.forward()

            boxes = []
            for i in range(detections.shape[2]):
                confidence = detections[0, 0, i, 2]
                if confidence < self.conf_threshold:
                    continue

                box = detections[0, 0, i, 3:7] * [w, h, w, h]
                x1, y1, x2, y2 = box.astype(int)

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(w, x2)
                y2 = min(h, y2)

                boxes.append((x1, y1, x2 - x1, y2 - y1))

            with self.lock:
                self.latest_boxes = boxes

            time.sleep(0.03)

    def get_boxes(self):
        with self.lock:
            return list(self.latest_boxes)
