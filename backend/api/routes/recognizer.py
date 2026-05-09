from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from services.frame_processor import FrameProcessor
from core.logger import logger
import asyncio

router = APIRouter(prefix="/recognizer", tags=["recognizer"])

frame_processor = FrameProcessor()

@router.websocket("/ws")
async def websocket_recognizer(websocket: WebSocket):
    """Realtime frame streaming via WebSocket"""
    await websocket.accept()
    logger.info("client_connected", client=websocket.client)

    try:
        while True:
            # Receive frame as binary
            message = await websocket.receive()
            
            if message["type"] == "websocket.disconnect": break

            if "bytes" in message:
                # BINARY FRAME (Recommended: JPEG bytes)
                frame_bytes: bytes = message["bytes"]

                # Optional metadata sent just before the frame (last text message)
                metadata = getattr(websocket, "_last_metadata", {})

                print("I received a frame")
                # result = {}
                result = await frame_processor.process_frame(frame_bytes, metadata)

                await websocket.send_json({
                    **result,
                    "timestamp": asyncio.get_event_loop().time()
                })

    except WebSocketDisconnect:
        logger.info("client_disconnected", client=websocket.client)
    except Exception as e:
        logger.error("websocket_error", error=str(e))
        await websocket.close()