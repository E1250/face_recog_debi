import asyncio
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from services.face_detection import YuNetFaceDetector
from core.logger import logger


class FrameProcessor:
    """Handles frame processing - ready for real AI models."""

    def __init__(self):
        self.processing = False
        self.recognizer = YuNetFaceDetector()
        self.faces_output_dir = Path(__file__).resolve().parents[1] / "storage" / "detected_faces"
        self.faces_output_dir.mkdir(parents=True, exist_ok=True)

    def _save_detected_faces(self, frame: np.ndarray, detections: list[dict]) -> list[str]:
        saved_files = []
        if not isinstance(frame, np.ndarray):
            return saved_files

        frame_h, frame_w = frame.shape[:2]
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S_%f")

        for idx, det in enumerate(detections):
            bbox = det.get("bbox")
            if not bbox or len(bbox) != 4:
                continue

            x1, y1, x2, y2 = map(int, bbox)
            x1 = max(0, min(x1, frame_w - 1))
            y1 = max(0, min(y1, frame_h - 1))
            x2 = max(0, min(x2, frame_w))
            y2 = max(0, min(y2, frame_h))

            if x2 <= x1 or y2 <= y1:
                continue

            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue

            file_name = f"face_{timestamp}_{idx}_{uuid4().hex[:8]}.jpg"
            file_path = self.faces_output_dir / file_name
            if cv2.imwrite(str(file_path), face_crop):
                saved_files.append(str(file_path))

        return saved_files

    async def process_frame(self, frame_bytes: bytes, metadata: dict = None) -> dict:
        """Process incoming frame bytes (JPEG/PNG)."""
        if not frame_bytes:
            raise ValueError("Empty frame received")

        metadata = metadata or {}

        try:
            # detect() is synchronous and expects encoded frame bytes.
            detections = self.recognizer.detect(frame_bytes=frame_bytes)
            frame = self.recognizer.bytes_to_frame(frame_bytes)
            frame_shape = list(map(int, frame.shape)) if isinstance(frame, np.ndarray) else None
            saved_faces = self._save_detected_faces(frame=frame, detections=detections)

            return {
                "status": "success",
                "detections": detections,
                "saved_faces_count": len(saved_faces),
                "saved_faces": saved_faces,
                "frame_shape": frame_shape,
                "processed_at": asyncio.get_event_loop().time(),
                "metadata": metadata
            }

        except Exception as e:
            logger.error("frame_decode_failed", error=str(e))
            return {
                "status": "error",
                "error": "Failed to decode frame",
                "metadata": metadata
            }


# Singleton instance
frame_processor = FrameProcessor()