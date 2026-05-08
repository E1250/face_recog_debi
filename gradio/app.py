import gradio as gr
import numpy as np
import asyncio
import json
import base64
import cv2
from websockets import connect
import time

WEBSOCKET_URL = "ws://localhost:8765"   # ← Change if your port is different

# Global connection
ws_conn = None

async def send_to_websocket(frame: np.ndarray):
    global ws_conn
    if frame is None:
        return
    
    try:
        # Convert to JPEG
        success, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not success:
            return
            
        b64 = base64.b64encode(buffer).decode('utf-8')

        data = {
            "type": "frame",
            "timestamp": time.time(),
            "image": b64
        }

        if ws_conn is None or ws_conn.closed:
            ws_conn = await connect(WEBSOCKET_URL)
            print(f"✅ Connected to {WEBSOCKET_URL}")

        await ws_conn.send(json.dumps(data))
        
    except Exception as e:
        print(f"Send failed: {e}")


def on_frame(frame: np.ndarray):
    """This runs for every new frame from camera"""
    if frame is not None:
        # Send without blocking Gradio
        try:
            loop = asyncio.get_event_loop()
            asyncio.run_coroutine_threadsafe(send_to_websocket(frame), loop)
        except:
            pass
    return frame   # show preview


# ================== Gradio UI ==================
with gr.Blocks(title="Direct Webcam Stream") as demo:
    gr.Markdown("# Direct Webcam Stream to WebSocket\nNo recording needed")

    with gr.Row():
        input_img = gr.Image(
            sources=["webcam"],
            type="numpy",
            streaming=True,
            height=480,
            label="Live Camera"
        )
        
        preview_img = gr.Image(
            type="numpy",
            label="Preview",
            height=480
        )

    # This is the key part - direct streaming
    input_img.stream(
        fn=on_frame,
        inputs=input_img,
        outputs=preview_img,
        stream_every=0.1,      # 10 FPS - you can try 0.05 for faster
        time_limit=3600
    )

    gr.Markdown("**Frames are being sent live to your WebSocket**")

if __name__ == "__main__":
    print("Gradio:", gr.__version__)
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False
    )