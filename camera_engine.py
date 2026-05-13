from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Callable, Literal, Optional

import cv2
import numpy as np

FlipMode = Literal["Normal", "Mirror", "Vertical"]


@dataclass(frozen=True)
class CameraInfo:
    index: int
    label: str


class CameraEngine:
    def __init__(self, preferred_fps: int = 30, preview_max_size: int = 360) -> None:
        self._preferred_fps = int(preferred_fps)
        self._preview_max_size = int(preview_max_size)

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._reconnect_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        self._camera_index: int = 0
        self._flip_mode: FlipMode = "Mirror"
        self._virtual_backend: Optional[str] = None

        self._frame_callback: Optional[Callable[[np.ndarray], None]] = None
        self._status_callback: Optional[Callable[[str], None]] = None

    @staticmethod
    def list_cameras(max_index: int = 10, probe_frames: int = 1) -> list[CameraInfo]:
        cameras: list[CameraInfo] = []
        for idx in range(int(max_index)):
            cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
            try:
                if not cap.isOpened():
                    continue
                ok = False
                for _ in range(max(1, int(probe_frames))):
                    ret, frame = cap.read()
                    if ret and frame is not None and frame.size > 0:
                        ok = True
                        break
                if ok:
                    cameras.append(CameraInfo(index=idx, label=f"Camera {idx}"))
            finally:
                cap.release()
        return cameras

    def is_running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def configure(
        self,
        *,
        camera_index: Optional[int] = None,
        flip_mode: Optional[FlipMode] = None,
        virtual_backend: Optional[str] = None,
        preview_max_size: Optional[int] = None,
    ) -> None:
        with self._lock:
            if camera_index is not None and int(camera_index) != self._camera_index:
                self._camera_index = int(camera_index)
                self._reconnect_event.set()
            if flip_mode is not None:
                self._flip_mode = flip_mode
            if virtual_backend is not None:
                self._virtual_backend = virtual_backend
                self._reconnect_event.set()
            if preview_max_size is not None:
                self._preview_max_size = int(preview_max_size)

    def start(
        self,
        *,
        camera_index: int,
        flip_mode: FlipMode,
        frame_callback: Optional[Callable[[np.ndarray], None]] = None,
        status_callback: Optional[Callable[[str], None]] = None,
        virtual_backend: Optional[str] = None,
    ) -> None:
        self.stop()
        with self._lock:
            self._camera_index = int(camera_index)
            self._flip_mode = flip_mode
            self._frame_callback = frame_callback
            self._status_callback = status_callback
            self._virtual_backend = virtual_backend

            self._stop_event.clear()
            self._reconnect_event.clear()
            self._thread = threading.Thread(target=self._run, name="CameraEngine", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        with self._lock:
            thread = self._thread
            if thread is None:
                return
            self._stop_event.set()

        thread.join(timeout=3.0)
        with self._lock:
            self._thread = None
            self._stop_event.clear()
            self._reconnect_event.clear()

    def _status(self, message: str) -> None:
        cb = None
        with self._lock:
            cb = self._status_callback
        if cb is not None:
            try:
                cb(message)
            except Exception:
                pass

    def _emit_preview(self, rgb_frame: np.ndarray) -> None:
        cb = None
        max_size = 0
        with self._lock:
            cb = self._frame_callback
            max_size = self._preview_max_size
        if cb is None:
            return

        try:
            h, w = rgb_frame.shape[:2]
            if max_size > 0 and max(h, w) > max_size:
                scale = max_size / float(max(h, w))
                new_w = max(1, int(w * scale))
                new_h = max(1, int(h * scale))
                rgb_frame = cv2.resize(rgb_frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
            cb(rgb_frame)
        except Exception:
            pass

    def _apply_flip(self, frame_bgr: np.ndarray, flip_mode: FlipMode) -> np.ndarray:
        if flip_mode == "Mirror":
            return cv2.flip(frame_bgr, 1)
        if flip_mode == "Vertical":
            return cv2.flip(frame_bgr, 0)
        return frame_bgr

    def _run(self) -> None:
        try:
            import pyvirtualcam
        except Exception:
            self._status("pyvirtualcam is not installed. Install dependencies and restart.")
            return

        while not self._stop_event.is_set():
            with self._lock:
                camera_index = self._camera_index
                flip_mode = self._flip_mode
                backend = self._virtual_backend

            cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
            if not cap.isOpened():
                self._status(
                    f"Camera {camera_index} unavailable (busy or not found). Retrying..."
                )
                cap.release()
                self._sleep_interruptible(1.0)
                continue

            ret, frame = cap.read()
            if not ret or frame is None or frame.size == 0:
                self._status(f"Camera {camera_index} opened but no frames. Retrying...")
                cap.release()
                self._sleep_interruptible(1.0)
                continue

            fps = cap.get(cv2.CAP_PROP_FPS)
            if fps is None or fps <= 0 or fps > 120:
                fps = float(self._preferred_fps)

            height, width = frame.shape[:2]

            try:
                cam_kwargs: dict[str, object] = {
                    "width": width,
                    "height": height,
                    "fps": fps,
                    "fmt": pyvirtualcam.PixelFormat.RGB,
                }
                if backend is not None:
                    cam_kwargs["backend"] = backend
                cam = pyvirtualcam.Camera(**cam_kwargs)
            except Exception:
                self._status(
                    "Virtual camera backend not available. Install OBS Virtual Camera or UnityCapture and retry."
                )
                cap.release()
                self._sleep_interruptible(2.0)
                continue

            self._status(f"Streaming: Camera {camera_index} -> Virtual Camera ({width}x{height} @ {int(fps)}fps)")
            with cam:
                while not self._stop_event.is_set():
                    if self._reconnect_event.is_set():
                        self._reconnect_event.clear()
                        break

                    with self._lock:
                        flip_mode = self._flip_mode

                    ret, frame = cap.read()
                    if not ret or frame is None or frame.size == 0:
                        self._status("Camera feed lost. Reconnecting...")
                        break

                    frame = self._apply_flip(frame, flip_mode)
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                    try:
                        cam.send(rgb)
                        cam.sleep_until_next_frame()
                    except Exception:
                        self._status("Virtual camera send failed. Reconnecting...")
                        break

                    self._emit_preview(rgb)

            cap.release()
            self._sleep_interruptible(0.25)

        self._status("Stopped.")

    def _sleep_interruptible(self, seconds: float) -> None:
        end = time.time() + max(0.0, float(seconds))
        while not self._stop_event.is_set() and time.time() < end:
            time.sleep(0.05)
