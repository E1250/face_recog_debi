from fastapi import APIRouter
from core.logger import logger

router = APIRouter(tags=["health"])

@router.get("/health")
async def health():
    # Confirming and profing that server is working.
    return {"status": "healthy", "service": "face-recognizer-backend"}

@router.get("/live")
async def live():
    """Kubernetes-style liveness probe."""
    return {"status": "alive"}