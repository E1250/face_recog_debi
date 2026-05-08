import asyncio
import json
import websockets
from pathlib import Path
from datetime import datetime

async def test_with_image(image_path: str):
    uri = "ws://localhost:8000/api/v1/recognizer/ws"
    
    async with websockets.connect(uri) as ws:
        print(f"✅ Connected - Sending image: {image_path}")

        # Send metadata
        await ws.send(json.dumps({
            "source": "image_file",
            "filename": Path(image_path).name
        }))

        # Read and send image as bytes
        with open(image_path, "rb") as f:
            frame_bytes = f.read()

        await ws.send(frame_bytes)

        # Get response
        response = await ws.recv()
        result = json.loads(response)

        print(f"✅ Received at {datetime.now().strftime('%H:%M:%S')}")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    # Usage
    asyncio.run(test_with_image("test_image.jpg"))   # Change path