"""Serve the PS overhead and left-wrist V4L2 color streams to Astra."""

import argparse
from contextlib import ExitStack
from pathlib import Path
import subprocess
from threading import Thread
import time
from types import SimpleNamespace

import numpy as np
from gello.cameras.preview import CameraPreview


WIDTH, HEIGHT = 640, 480
FRAME_BYTES = WIDTH * HEIGHT * 3


class ColorStream:
    def __init__(self, device):
        self.latest = None
        self.process = subprocess.Popen([
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-f", "v4l2", "-input_format", "yuyv422", "-video_size", f"{WIDTH}x{HEIGHT}",
            "-framerate", "30", "-i", str(device),
            "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
        ], stdout=subprocess.PIPE)
        self.thread = Thread(target=self.read, daemon=True)
        self.thread.start()

    def read(self):
        while len(data := self.process.stdout.read(FRAME_BYTES)) == FRAME_BYTES:
            rgb = np.frombuffer(data, dtype=np.uint8).reshape(HEIGHT, WIDTH, 3)
            self.latest = SimpleNamespace(rgb=rgb, host_timestamp=time.monotonic())

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.thread.join(timeout=2)
        self.process.stdout.close()


class PreviewRig:
    def __init__(self, streams):
        self.streams = streams
        self.config = SimpleNamespace(cameras=streams)

    def latest_preview_frames(self):
        return {name: frame for name, stream in self.streams.items()
                if (frame := stream.latest) is not None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", default="/dev/video_overhead", type=Path)
    parser.add_argument("--left", default="/dev/video_left", type=Path)
    args = parser.parse_args()
    devices = {"main": args.main, "left": args.left}
    for name, device in devices.items():
        if not device.is_char_device():
            parser.error(f"{name} camera missing: {device}")
    if args.main.samefile(args.left):
        parser.error("main and left must be different color devices")

    with ExitStack() as stack:
        streams = {}
        for name, device in devices.items():
            stream = streams[name] = ColorStream(device)
            stack.callback(stream.close)
        rig = PreviewRig(streams)
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline:
            for name, stream in streams.items():
                if stream.process.poll() is not None:
                    raise SystemExit(f"{name} camera failed to stream from {devices[name]}")
            if len(rig.latest_preview_frames()) == len(streams):
                break
            time.sleep(.05)
        else:
            raise SystemExit("Timed out waiting for overhead and left-wrist frames")
        preview = CameraPreview(rig, port=8765, lang="en")
        stack.callback(preview.close)
        preview.start()
        print("Overhead and left wrist streaming at http://127.0.0.1:8765/", flush=True)
        while True:
            time.sleep(.5)
            for name, stream in streams.items():
                if stream.latest is None or time.monotonic() - stream.latest.host_timestamp > 2:
                    raise SystemExit(f"{name} camera stream stopped")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
