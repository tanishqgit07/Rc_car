"""Lightweight MJPEG HTTP streaming server for sharing the webcam over the network."""

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import threading
import time
from typing import Optional

import cv2

from collect_data import open_camera
import config


INDEX_HTML = """<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>RC Car Camera Stream</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #121212; color: #eee; margin: 24px; }
    img { max-width: 100%; border: 1px solid #333; border-radius: 6px; }
    code { background: #222; padding: 2px 6px; border-radius: 4px; }
  </style>
</head>
<body>
  <h2>RC Car Parking Camera Stream</h2>
  <p>OpenCV stream URL: <code>/video</code> &nbsp;|&nbsp; Snapshot: <a href="/snapshot.jpg" style="color:#6cf">/snapshot.jpg</a></p>
  <img src="/video" alt="Live Camera Stream" />
</body>
</html>
"""


class CameraBroadcaster:
    """Continuously captures frames from one camera and shares encoded JPEGs to HTTP clients."""

    def __init__(self, source: int, width: int, height: int, jpeg_quality: int = 85) -> None:
        self.cap = open_camera(source, width, height)
        self.width = width
        self.height = height
        self.jpeg_quality = jpeg_quality

        self._cond = threading.Condition()
        self._running = False
        self._latest_jpeg: Optional[bytes] = None
        self._frame_seq = 0
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        """Start the background camera capture thread."""
        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Stop capturing and release the underlying camera."""
        self._running = False
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self.cap.release()

    def _capture_loop(self) -> None:
        encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
        while self._running:
            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.02)
                continue

            if frame.shape[1] != self.width or frame.shape[0] != self.height:
                frame = cv2.resize(frame, (self.width, self.height))

            ok, buf = cv2.imencode(".jpg", frame, encode_params)
            if not ok:
                continue

            with self._cond:
                self._latest_jpeg = buf.tobytes()
                self._frame_seq += 1
                self._cond.notify_all()

    def get_latest_jpeg(self) -> Optional[bytes]:
        """Return the most recent JPEG frame if available."""
        with self._cond:
            return self._latest_jpeg

    def wait_for_next_jpeg(self, last_seq: int, timeout: float = 2.0) -> tuple[int, Optional[bytes]]:
        """Block until a newer frame sequence arrives or timeout expires."""
        with self._cond:
            self._cond.wait_for(lambda: not self._running or self._frame_seq > last_seq, timeout=timeout)
            if not self._running or self._latest_jpeg is None:
                return last_seq, None
            return self._frame_seq, self._latest_jpeg


class MJPEGServer(ThreadingHTTPServer):
    """Threaded HTTP server carrying a shared CameraBroadcaster instance."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address, RequestHandlerClass, broadcaster: CameraBroadcaster) -> None:
        self.broadcaster = broadcaster
        super().__init__(server_address, RequestHandlerClass)


class StreamRequestHandler(BaseHTTPRequestHandler):
    """Serves /, /video (MJPEG), and /snapshot.jpg."""

    def log_message(self, format: str, *args) -> None:
        # Suppress noisy per-request logs while streaming.
        return

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            body = INDEX_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/snapshot.jpg":
            jpeg = self.server.broadcaster.get_latest_jpeg()
            if jpeg is None:
                self.send_error(503, "Camera frame not ready yet")
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(jpeg)))
            self.end_headers()
            self.wfile.write(jpeg)
        elif self.path == "/video":
            self._serve_mjpeg()
        else:
            self.send_error(404, "Not Found")

    def _serve_mjpeg(self) -> None:
        boundary = "frame"
        self.send_response(200)
        self.send_header("Age", "0")
        self.send_header("Cache-Control", "no-cache, private")
        self.send_header("Pragma", "no-cache")
        self.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary}")
        self.end_headers()

        last_seq = 0
        try:
            while True:
                last_seq, jpeg = self.server.broadcaster.wait_for_next_jpeg(last_seq)
                if jpeg is None:
                    break
                header = (
                    f"--{boundary}\r\n"
                    f"Content-Type: image/jpeg\r\n"
                    f"Content-Length: {len(jpeg)}\r\n\r\n"
                ).encode("ascii")
                self.wfile.write(header)
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream USB webcam as MJPEG over HTTP.")
    parser.add_argument("--source", type=int, default=config.STREAM_CAMERA_SOURCE, help="Camera index")
    parser.add_argument("--host", default=config.STREAM_HOST, help="Bind host")
    parser.add_argument("--port", type=int, default=config.STREAM_PORT, help="Bind port")
    parser.add_argument("--quality", type=int, default=85, help="JPEG quality (1-100)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    broadcaster = CameraBroadcaster(
        source=args.source,
        width=config.FRAME_WIDTH,
        height=config.FRAME_HEIGHT,
        jpeg_quality=args.quality,
    )
    broadcaster.start()
    server = MJPEGServer((args.host, args.port), StreamRequestHandler, broadcaster)

    print(f"Streaming camera index {args.source} at http://127.0.0.1:{args.port}/video")
    print(f"Browser preview: http://127.0.0.1:{args.port}/  (Press Ctrl+C to stop)")

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping stream server...")
    finally:
        server.shutdown()
        server.server_close()
        broadcaster.stop()


if __name__ == "__main__":
    main()
