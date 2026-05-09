import cv2
import numpy as np
from pathlib import Path
from typing import List, Dict


class YuNetFaceDetector:
    def __init__(self, model_path: str = "face_detection_yunet_2023mar.onnx", input_size=(320, 320), conf_threshold=0.6):
        """
        OpenCV YuNet Face Detector - Lightweight and High Performance.
        """
        self.input_size = input_size
        self.conf_threshold = conf_threshold
        self.detector = None
        self.fallback_cascades = []
        self.backend = "none"

        model_file = Path(model_path)
        if not model_file.is_file():
            # Fall back to model path relative to this service file.
            model_file = Path(__file__).resolve().parent / model_path
        
        # Initialize the OpenCV DNN Face Detector
        try:
            self.detector = cv2.FaceDetectorYN.create(
                model=str(model_file),
                config="",
                input_size=input_size,
                score_threshold=conf_threshold,
                nms_threshold=0.3,
                top_k=5000
            )
            self.backend = "yunet"
            print("✅ YuNet Face Detector initialized successfully")
        except Exception as e:
            print(f"❌ Failed to load YuNet model: {e}")
            print(f"💡 Tried model path: {model_file}")
            print("💡 Falling back to OpenCV Haar detectors.")
            self._init_fallback()

    def _init_fallback(self) -> None:
        cascade_names = [
            "haarcascade_frontalface_default.xml",
            "haarcascade_frontalface_alt2.xml",
            "haarcascade_profileface.xml",
        ]

        for name in cascade_names:
            cascade_path = Path(cv2.data.haarcascades) / name
            cascade = cv2.CascadeClassifier(str(cascade_path))
            if cascade.empty():
                print(f"❌ Failed to load Haar cascade: {cascade_path}")
                continue
            self.fallback_cascades.append(cascade)
            print(f"✅ Haar cascade detector initialized: {cascade_path}")

        if self.fallback_cascades:
            self.backend = "haar"
        else:
            self.backend = "none"

    def bytes_to_frame(self, frame_bytes: bytes) -> np.ndarray:
        nparr = np.frombuffer(frame_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        return frame

    def detect(self, frame_bytes: bytes) -> List[Dict]:
        try:
            frame = self.bytes_to_frame(frame_bytes)
            if frame is None:
                return []

            detections = []
            h, w, _ = frame.shape

            if self.detector is not None:
                # Update input size for current frame
                self.detector.setInputSize((w, h))

                # YuNet faces: [x, y, w, h, right_eye_x, right_eye_y, ..., score]
                _, faces = self.detector.detect(frame)

                if faces is not None:
                    for face in faces:
                        confidence = face[-1]
                        x, y, width, height = map(int, face[:4])
                        x1, y1 = max(0, x), max(0, y)
                        x2, y2 = min(w, x + width), min(h, y + height)

                        detections.append({
                            "bbox": (x1, y1, x2, y2),
                            "confidence": round(float(confidence), 4),
                            "landmarks": face[4:14].reshape(5, 2).astype(int).tolist(),
                            "detector": self.backend,
                        })
                return detections

            if self.fallback_cascades:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.equalizeHist(gray)
                collected = []

                for cascade in self.fallback_cascades:
                    faces = cascade.detectMultiScale(
                        gray,
                        scaleFactor=1.05,
                        minNeighbors=2,
                        minSize=(20, 20),
                    )
                    for (x, y, width, height) in faces:
                        x1, y1 = int(max(0, x)), int(max(0, y))
                        x2, y2 = int(min(w, x + width)), int(min(h, y + height))
                        if x2 <= x1 or y2 <= y1:
                            continue
                        collected.append((x1, y1, x2, y2))

                unique_boxes = list(dict.fromkeys(collected))
                for box in unique_boxes:
                    detections.append({
                        "bbox": box,
                        "confidence": 1.0,
                        "landmarks": [],
                        "detector": self.backend,
                    })

            return detections

        except Exception as e:
            print(f"❌ YuNet Detection error: {e}")
            return []

    def draw_detections(self, frame: np.ndarray, detections: List[Dict]) -> np.ndarray:
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            conf = det["confidence"]
            
            # Draw Face Box
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 255), 2)
            
            # Draw Landmarks (Eyes, Nose, Mouth corners)
            for (lx, ly) in det["landmarks"]:
                cv2.circle(frame, (lx, ly), 2, (0, 255, 255), -1)

            cv2.putText(frame, f"YuNet: {conf:.2f}", (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)
        return frame

# ========================== USAGE EXAMPLE ==========================
if __name__ == "__main__":
    # Note: Requires face_detection_yunet_2023mar.onnx in the same directory
    detector = YuNetFaceDetector()