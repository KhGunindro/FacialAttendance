import cv2
from app.face.recognizer import FaceRecognizer

rec = FaceRecognizer("models/sface.onnx")

img = cv2.imread("test_face.jpg")
print("Loaded:", img is not None)

emb = rec.extract(img)
print("Embedding shape:", emb.shape)
print("Norm:", (emb @ emb) ** 0.5)
