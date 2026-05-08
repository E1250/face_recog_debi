from fastapi import APIRouter, WebSocket, WebSocketDisconnect, Depends
from typing import Dict
import json

from core.logger import logger
from schemas.recognizer import RecognitionResponse

router = APIRouter(prefix="/recognizer", tags=["recognizer"])

@router.websocket("/ws")
async def websocket_recognizer(websocket: WebSocket):
    """Realtime frame streaming via WebSocket"""
    await websocket.accept()
    logger.info("client_connected", client=websocket.client)

    try:
        while True:
            # Receive frame as binary + optional JSON metadata
            data = await websocket.receive()
            
            if data["type"] == "websocket.disconnect":
                break

            if "bytes" in data:
                frame_bytes = data["bytes"]
                metadata = {}
                
                # Optional text message for metadata (JSON)
                if "text" in data:
                    try:
                        metadata = json.loads(data["text"])
                    except:
                        pass

                # TODO pass the frame into frame processor. 
                # result = await frame_processor.process_frame(frame_bytes, metadata)
                
                # Send back result as JSON
                await websocket.send_json(result)

    except WebSocketDisconnect:
        logger.info("client_disconnected", client=websocket.client)
    except Exception as e:
        logger.error("websocket_error", error=str(e))
        await websocket.close()