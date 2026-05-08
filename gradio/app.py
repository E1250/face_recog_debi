import gradio as gr
import numpy as np
import cv2
from websockets import connect
from websockets.exceptions import ConnectionClosed

WEBSOCKET_URL = "ws://localhost:8000/api/v1/recognizer/ws"

# Keep one websocket connection and recreate it only on failure.
ws_conn = None
ws_connecting = False


async def get_or_create_connection():
    global ws_conn, ws_connecting
    if ws_conn is not None:
        return ws_conn

    if ws_connecting:
        return None

    try:
        ws_connecting = True
        print(f"Connecting to {WEBSOCKET_URL}...")
        ws_conn = await connect(WEBSOCKET_URL, ping_interval=10, ping_timeout=30)
        print("WebSocket connected.")
        return ws_conn
    except Exception as e:
        print(f"Connection failed: {e}")
        ws_conn = None
        return None
    finally:
        ws_connecting = False


async def send_to_websocket(frame: np.ndarray):
    global ws_conn
    if frame is None:
        return

    try:
        success, jpeg_bytes = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if not success:
            return
        conn = await get_or_create_connection()
        if conn:
            await conn.send(jpeg_bytes.tobytes())
    except ConnectionClosed:
        ws_conn = None
    except Exception as e:
        print(f"Send error: {e}")
        ws_conn = None


async def on_frame(frame: np.ndarray):
    await send_to_websocket(frame)
    return frame


# ================== Gradio UI ==================
with gr.Blocks(title="Webcam Stream") as demo:
    gr.Markdown("# Webcam -> WebSocket")

    with gr.Row():
        live = gr.Image(
            sources=["webcam"],
            type="numpy",
            streaming=True,
            height=520,
            label="Live Camera"
        )
        
        preview = gr.Image(type="numpy", label="Preview", height=520)

    live.stream(
        fn=on_frame,
        inputs=live,
        outputs=preview,
        stream_every=0.12,
        time_limit=3600
    )

if __name__ == "__main__":
    print("Gradio version:", gr.__version__)
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        share=False
    )