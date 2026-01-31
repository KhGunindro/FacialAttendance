from fastapi import FastAPI, Query
from fastapi.responses import StreamingResponse
import cv2
import time
import numpy as np
from app.db.database import load_students


from app.config import GST_PIPELINE
from app.video.gst_capture import VideoCapture
from app.face.detector import FaceDetector
from app.face.recognizer import FaceRecognizer
from app.db.database import insert_student

app = FastAPI()

# These will be initialized at startup
video_capture = None
face_detector = None
face_recognizer = None
known_students = []
SIMILARITY_THRESHOLD = 0.45


@app.on_event("startup")
def startup_event():
    global video_capture, face_detector, face_recognizer

    print("[STARTUP] Initializing video capture...")
    video_capture = VideoCapture(GST_PIPELINE)
    video_capture.start()

    print("[STARTUP] Initializing face detector (SSD)...")
    face_detector = FaceDetector(
        model_path="models/face_res10.caffemodel",
        config_path="models/face_deploy.prototxt",
        conf_threshold=0.5
    )
    face_detector.start(video_capture)
 

    print("[STARTUP] Initializing face recognizer...")
    face_recognizer = FaceRecognizer("models/sface.onnx")

    print("[STARTUP] Loading enrolled students...")
    global known_students
    known_students = load_students()
    print(f"[STARTUP] Loaded {len(known_students)} students")

    print("[STARTUP] System ready.")

def cosine_similarity(a, b):
    """
    Compute cosine similarity between two L2-normalized vectors.
    """
    return float(a @ b)

def mjpeg_stream():
    while True:
        frame = video_capture.get_frame()
        if frame is None:
            continue

        boxes = face_detector.get_boxes()

        for (x, y, w, h) in boxes:
            face_crop = frame[y:y+h, x:x+w]
            label = "Unknown"
            score = 0.0

            try:
                embedding = face_recognizer.extract(face_crop)
            except Exception:
                continue

            best_match = None
            best_score = -1.0

            for student in known_students:
                sim = cosine_similarity(
                    embedding,
                    student["embedding"]
                )

                if sim > best_score:
                    best_score = sim
                    best_match = student

            if best_score >= SIMILARITY_THRESHOLD:
                label = best_match["name"]
                score = best_score

            # Draw bounding box
            cv2.rectangle(
                frame,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            # Draw label
            text = f"{label} ({score:.2f})" if label != "Unknown" else "Unknown"
            cv2.putText(
                frame,
                text,
                (x, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        ok, jpeg = cv2.imencode(".jpg", frame)
        if not ok:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" +
            jpeg.tobytes() +
            b"\r\n"
        )


@app.get("/video")
def video_feed():
    return StreamingResponse(
        mjpeg_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )


@app.post("/enroll")
def enroll_student(
    name: str = Query(..., min_length=1),
    samples: int = 20
):
    print(f"[ENROLL] Starting enrollment for {name}")

    collected_embeddings = []
    start_time = time.time()
    timeout = 30

    while len(collected_embeddings) < samples:
        if time.time() - start_time > timeout:
            print("[ENROLL] Timeout")
            return {
                "status": "failed",
                "reason": "timeout",
                "samples_collected": len(collected_embeddings)
            }

        frame = video_capture.get_frame()
        if frame is None:
            continue

        boxes = face_detector.get_boxes()
        if len(boxes) != 1:
            print(f"[ENROLL] Skipping frame, faces={len(boxes)}")
            continue

        x, y, w, h = boxes[0]
        face_crop = frame[y:y+h, x:x+w]
        if face_crop.size == 0:
            continue

        try:
            emb = face_recognizer.extract(face_crop)
        except Exception as e:
            print("[ENROLL] Embedding error:", e)
            continue

        collected_embeddings.append(emb)
        print(f"[ENROLL] Collected {len(collected_embeddings)}/{samples}")
        time.sleep(0.1)

    avg_embedding = np.mean(collected_embeddings, axis=0)
    avg_embedding /= np.linalg.norm(avg_embedding)

    insert_student(name, avg_embedding)

    print("[ENROLL] Enrollment complete")

    return {
        "status": "success",
        "name": name,
        "samples_collected": samples
    }
