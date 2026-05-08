from pydantic import BaseModel, Field
from typing import Dict, Any, Optional

class FrameRequest(BaseModel):
    metadata: Optional[Dict[str, Any]] = Field(default_factory=dict)

class RecognitionResponse(BaseModel):
    status: str
    detections: list
    processed_at: float
    frame_shape: tuple