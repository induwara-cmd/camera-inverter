from __future__ import annotations

import os
import queue
import re
import sys
import tkinter as tk
from typing import Optional

import customtkinter as ctk
import numpy as np
from PIL import Image

from camera_engine import CameraEngine, FlipMode


class App(ctk.CTk):
    def __init__(self) -> None:
        super().__init__()

        ctk.set_appearance_mode("Dark")
        ctk.set_default_color_theme("dark-blue")

        self.title("Camera Inverter (Virtual Camera)")
        self.geometry("560x460")
        self.minsize(560, 460)
        self._apply_window_icon()

        self._engine = CameraEngine(preferred_fps=30, preview_max_size=420)

        self._preview_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=1)
        self._status_queue: queue.Queue[str] = queue.Queue(maxsize=10)
        self._preview_image: Optional[ctk.CTkImage] = None

        self._device_values: list[str] = []
        self._selected_device = tk.StringVar(value="")
        self._selected_flip = tk.StringVar(value="Mirror")

        self._build_ui()
        self._refresh_devices()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(30, self._pump_queues)

    @staticmethod
    def _resource_path(relative_path: str) -> str:
        base = getattr(sys, "_MEIPASS", os.path.abspath(os.path.dirname(__file__)))
        return os.path.join(base, relative_path)

    def _apply_window_icon(self) -> None:
        icon_path = self._resource_path("app.ico")
        try:
            if os.path.exists(icon_path):
                self.iconbitmap(icon_path)
            else:
                self.iconbitmap(sys.executable)
        except Exception:
            pass

    def _build_ui(self) -> None:
        corner = 14
        root = ctk.CTkFrame(self, corner_radius=corner, fg_color=("gray95", "gray10"))
        root.pack(fill="both", expand=True, padx=16, pady=16)

        header = ctk.CTkFrame(root, corner_radius=corner)
        header.pack(fill="x", padx=12, pady=(12, 10))
        ctk.CTkLabel(
            header,
            text="Virtual Camera Mirror / Inverter",
            font=ctk.CTkFont(size=16, weight="bold"),
        ).pack(anchor="w", padx=10, pady=(10, 2))
        ctk.CTkLabel(
            header,
            text="Select a camera, choose a flip mode, then start streaming to a virtual camera device.",
            text_color=("gray35", "gray70"),
        ).pack(anchor="w", padx=10, pady=(0, 10))

        top = ctk.CTkFrame(
            root,
            corner_radius=corner,
            border_width=1,
            fg_color=("gray92", "gray13"),
            border_color=("gray80", "gray25"),
        )
        top.pack(fill="x", padx=12, pady=(0, 10))

        ctk.CTkLabel(top, text="Physical Camera").grid(
            row=0, column=0, sticky="w", padx=(10, 8), pady=(10, 4)
        )
        self._device_menu = ctk.CTkOptionMenu(
            top,
            variable=self._selected_device,
            values=["(Scanning...)"],
            command=self._on_device_change,
            corner_radius=corner,
            height=34,
        )
        self._device_menu.grid(row=1, column=0, sticky="ew", padx=(10, 8), pady=(0, 10))

        self._refresh_btn = ctk.CTkButton(
            top,
            text="Refresh",
            width=110,
            height=34,
            corner_radius=corner,
            command=self._refresh_devices,
        )
        self._refresh_btn.grid(row=1, column=1, sticky="e", padx=(8, 10), pady=(0, 10))

        ctk.CTkLabel(top, text="Flip Mode").grid(
            row=0, column=2, sticky="w", padx=(12, 8), pady=(10, 4)
        )
        self._flip_menu = ctk.CTkSegmentedButton(
            top,
            variable=self._selected_flip,
            values=["Normal", "Mirror", "Vertical"],
            command=self._on_flip_change,
            corner_radius=corner,
            height=34,
        )
        self._flip_menu.grid(row=1, column=2, sticky="e", padx=(12, 10), pady=(0, 10))

        top.grid_columnconfigure(0, weight=1)
        top.grid_columnconfigure(2, weight=0)

        controls = ctk.CTkFrame(
            root,
            corner_radius=corner,
            border_width=1,
            fg_color=("gray92", "gray13"),
            border_color=("gray80", "gray25"),
        )
        controls.pack(fill="x", padx=12, pady=(0, 10))

        self._start_btn = ctk.CTkButton(
            controls,
            text="Start Virtual Camera",
            height=38,
            corner_radius=corner,
            command=self._toggle_start,
        )
        self._start_btn.pack(side="left", padx=10, pady=10)

        self._status = ctk.CTkLabel(
            controls,
            text="Idle.",
            anchor="w",
            text_color=("gray25", "gray80"),
        )
        self._status.pack(side="left", fill="x", expand=True, padx=(10, 10), pady=10)

        preview_frame = ctk.CTkFrame(
            root,
            corner_radius=corner,
            border_width=1,
            fg_color=("gray92", "gray13"),
            border_color=("gray80", "gray25"),
        )
        preview_frame.pack(fill="both", expand=True, padx=12, pady=(0, 12))

        ctk.CTkLabel(preview_frame, text="Preview").pack(anchor="w", padx=10, pady=(10, 6))
        self._preview_label = ctk.CTkLabel(
            preview_frame,
            text="No preview yet.",
            corner_radius=corner,
            fg_color=("gray90", "gray16"),
            text_color=("gray20", "gray80"),
        )
        self._preview_label.pack(fill="both", expand=True, padx=10, pady=(0, 10))

    def _refresh_devices(self) -> None:
        cameras = self._engine.list_cameras(max_index=10)
        if not cameras:
            self._device_values = ["(No cameras found)"]
            self._device_menu.configure(values=self._device_values)
            self._selected_device.set(self._device_values[0])
            self._start_btn.configure(state="disabled")
            self._set_status("No cameras detected.")
            return

        self._device_values = [f"{c.label} (Index {c.index})" for c in cameras]
        self._device_menu.configure(values=self._device_values)
        if self._selected_device.get() not in self._device_values:
            self._selected_device.set(self._device_values[0])
        self._start_btn.configure(state="normal")
        self._set_status("Ready.")

    def _parse_device_index(self) -> Optional[int]:
        value = self._selected_device.get()
        m = re.search(r"Index\s+(\d+)\)", value)
        if not m:
            return None
        return int(m.group(1))

    def _get_flip_mode(self) -> FlipMode:
        value = self._selected_flip.get()
        if value not in ("Normal", "Mirror", "Vertical"):
            return "Mirror"
        return value  # type: ignore[return-value]

    def _toggle_start(self) -> None:
        if self._engine.is_running():
            self._engine.stop()
            self._start_btn.configure(text="Start Virtual Camera")
            return

        idx = self._parse_device_index()
        if idx is None:
            self._set_status("Select a valid camera.")
            return

        self._engine.start(
            camera_index=idx,
            flip_mode=self._get_flip_mode(),
            frame_callback=self._on_frame_from_engine,
            status_callback=self._on_status_from_engine,
            virtual_backend=None,
        )
        self._start_btn.configure(text="Stop")

    def _on_device_change(self, _value: str) -> None:
        if not self._engine.is_running():
            return
        idx = self._parse_device_index()
        if idx is None:
            return
        self._engine.configure(camera_index=idx)

    def _on_flip_change(self, _value: str) -> None:
        self._engine.configure(flip_mode=self._get_flip_mode())

    def _on_frame_from_engine(self, rgb_frame: np.ndarray) -> None:
        try:
            while True:
                self._preview_queue.get_nowait()
        except queue.Empty:
            pass
        try:
            self._preview_queue.put_nowait(rgb_frame)
        except queue.Full:
            pass

    def _on_status_from_engine(self, message: str) -> None:
        try:
            self._status_queue.put_nowait(message)
        except queue.Full:
            pass

    def _set_status(self, message: str) -> None:
        self._status.configure(text=message)

    def _pump_queues(self) -> None:
        try:
            while True:
                msg = self._status_queue.get_nowait()
                self._set_status(msg)
        except queue.Empty:
            pass

        try:
            frame = self._preview_queue.get_nowait()
            self._update_preview(frame)
        except queue.Empty:
            pass

        self.after(30, self._pump_queues)

    def _update_preview(self, rgb_frame: np.ndarray) -> None:
        img = Image.fromarray(rgb_frame)

        label_w = max(1, self._preview_label.winfo_width())
        label_h = max(1, self._preview_label.winfo_height())
        max_w = max(1, label_w - 20)
        max_h = max(1, label_h - 20)

        w, h = img.size
        scale = min(max_w / float(w), max_h / float(h))
        new_w = max(1, int(w * scale))
        new_h = max(1, int(h * scale))

        img = img.resize((new_w, new_h), Image.Resampling.BILINEAR)

        ctk_img = ctk.CTkImage(light_image=img, dark_image=img, size=(new_w, new_h))
        self._preview_image = ctk_img
        self._preview_label.configure(image=ctk_img, text="")

    def _on_close(self) -> None:
        try:
            self._engine.stop()
        finally:
            self.destroy()


def main() -> None:
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
