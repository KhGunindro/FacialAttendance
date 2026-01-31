import cv2
import numpy as np
import threading


class FaceRecognizer:
    """
    Face embedding extractor using OpenCV SFace (ONNX).

    Guarantees:
    - Thread-safe access to OpenCV DNN
    - Fixed 128-D embedding output
    - L2-normalized embeddings (cosine-ready)
    - Defensive input validation
    """

    def __init__(self, model_path: str):
        """
        Initialize the SFace recognizer.

        Args:
            model_path (str): Path to sface.onnx
        """

        # Load OpenCV SFace model
        self.recognizer = cv2.FaceRecognizerSF.create(
            model_path,
            ""
        )

        # OpenCV DNN is NOT thread-safe
        # Protect every inference with a lock
        self.lock = threading.Lock()

    def extract(self, face_bgr: np.ndarray) -> np.ndarray:
        """
        Extract a face embedding from a BGR face crop.

        Args:
            face_bgr (np.ndarray): BGR image of a single face (H x W x 3)

        Returns:
            np.ndarray: 128-D L2-normalized embedding (float32)

        Raises:
            ValueError: If input image is invalid
            RuntimeError: If model inference fails
        """

        # -----------------------------
        # Defensive input validation
        # -----------------------------
        if face_bgr is None:
            raise ValueError("FaceRecognizer.extract(): input image is None")

        if not isinstance(face_bgr, np.ndarray):
            raise ValueError("FaceRecognizer.extract(): input is not a numpy array")

        if face_bgr.size == 0:
            raise ValueError("FaceRecognizer.extract(): empty image array")

        if len(face_bgr.shape) != 3 or face_bgr.shape[2] != 3:
            raise ValueError(
                f"FaceRecognizer.extract(): expected BGR image, got shape {face_bgr.shape}"
            )

        # -----------------------------
        # Run embedding extraction
        # -----------------------------
        try:
            with self.lock:
                embedding = self.recognizer.feature(face_bgr)
        except cv2.error as e:
            raise RuntimeError(f"SFace inference failed: {e}")

        # -----------------------------
        # Post-processing
        # -----------------------------
        embedding = embedding.flatten().astype(np.float32)

        if embedding.shape[0] != 128:
            raise RuntimeError(
                f"Unexpected embedding size: {embedding.shape[0]}"
            )

        # L2 normalization (CRITICAL)
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        else:
            raise RuntimeError("Zero-norm embedding encountered")

        return embedding
