import cv2
from typing import Generator

def mjpeg_generator(video_capture) -> Generator[bytes, None, None]:
    """
    Yield JPEG-encoded frames in MJPEG format
    suitable for browser streaming.
    """
    while True:
        frame = video_capture.get_frame()
        if frame is None:
            continue

        # Encode frame as JPEG
        success, jpeg = cv2.imencode(".jpg", frame)
        if not success:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            jpeg.tobytes() +
            b"\r\n"
        )
