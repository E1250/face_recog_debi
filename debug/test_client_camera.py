import asyncio
import json
import cv2
import websockets
from datetime import datetime

async def test_with_camera():
    uri = "ws://localhost:8000/api/v1/recognizer/ws"
    
    async with websockets.connect(uri) as ws:
        print("Connected to WebSocket")

        # Send metadata once
        await ws.send(json.dumps({
            "camera_id": "cam_01",
            "user_id": "test_user",
            "session_id": "sess_123"
        }))

        cap = cv2.VideoCapture(0)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                # Encode as JPEG (best balance of quality/speed)
                _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
                frame_bytes = buffer.tobytes()

                # Send binary frame
                await ws.send(frame_bytes)

                # Receive result
                response = await ws.recv()
                result = json.loads(response)
                
                print(f"[{datetime.now().strftime('%H:%M:%S')}] "
                      f"Detections: {len(result.get('detections', []))} | "
                      f"Saved: {result.get('saved_faces_count', 0)} | "
                      f"Shape: {result.get('frame_shape')}")

                await asyncio.sleep(0.03)  # ~30 FPS

        except KeyboardInterrupt:
            print("\nStopped by user")
        finally:
            cap.release()

if __name__ == "__main__":
    asyncio.run(test_with_camera())