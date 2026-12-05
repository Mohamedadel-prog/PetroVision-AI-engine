"""Opens a camera source: a dashboard camera's stream URL, or RTSP_CAMERA_URL.

Accepted values:
  rtsp://... | http://... | a video file    -> FFmpeg (IP cameras, phone apps, recordings)
  0, 1, ...  | /dev/video0                  -> a local USB / built-in webcam
                                               (V4L2 on Linux, DirectShow on Windows)
"""
import os
import sys

_LOCAL_PREFIXES = ("/dev/video",)


def parse_source(source: str):
    """Returns ("local", int index | "/dev/videoN") for a webcam, or ("stream", url) for everything else."""
    s = (source or "").strip()
    if s.isdigit():
        return "local", int(s)
    if s.startswith(_LOCAL_PREFIXES):
        return "local", s
    return "stream", s


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)) or default)
    except ValueError:
        return default


def open_capture(source: str):
    """Opens the source with the right OpenCV backend and low-latency settings."""
    import cv2

    kind, target = parse_source(source)
    if kind == "stream":
        cap = cv2.VideoCapture(target, cv2.CAP_FFMPEG)
    else:
        if sys.platform.startswith("linux"):
            backend = cv2.CAP_V4L2
        elif os.name == "nt":
            backend = cv2.CAP_DSHOW
        else:
            backend = cv2.CAP_ANY
        cap = cv2.VideoCapture(target, backend)
        if cap.isOpened():
            # MJPG lets USB webcams deliver 720p at full frame rate (raw YUYV is usually capped at ~5-10 fps).
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, _env_int("CAMERA_WIDTH", 1280))
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, _env_int("CAMERA_HEIGHT", 720))
            cap.set(cv2.CAP_PROP_FPS, _env_int("CAMERA_FPS", 30))
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap
