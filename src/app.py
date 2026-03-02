"""
tflite-npu-camera-app-luna  —  SSD object detection on Luna SL1680

Camera → TFLite (SyNAP NPU via VX delegate) → GStreamer display

Differences from i.MX8MP version:
  - No ISP init (no /proc/vsi/isp_subdev0 on SL1680)
  - VX delegate at /usr/lib/aarch64-linux-gnu/libvx_delegate.so
  - SyNAP NPU (/dev/synap) instead of Vivante (/dev/galcore)
"""

import glob
import os
import subprocess
import sys
import cv2
import numpy as np
from time import time
import tflite_runtime.interpreter as tf

# ── Environment variables ────────────────────────────────────────────

USE_HW_ACCELERATED_INFERENCE = os.environ.get("USE_HW_ACCELERATED_INFERENCE")

MINIMUM_SCORE = float(os.environ.get("MINIMUM_SCORE", "0.55"))

CAPTURE_DEVICE = os.environ.get("CAPTURE_DEVICE", "")

CAPTURE_RESOLUTION_X = int(os.environ.get("CAPTURE_RESOLUTION_X", "640"))
CAPTURE_RESOLUTION_Y = int(os.environ.get("CAPTURE_RESOLUTION_Y", "480"))
CAPTURE_FRAMERATE = int(os.environ.get("CAPTURE_FRAMERATE", "30"))

TFLITE_VX_DELEGATE = os.environ.get(
    "TFLITE_VX_DELEGATE",
    "/usr/lib/aarch64-linux-gnu/libvx_delegate.so"
)

CAPTURE_GST = os.environ.get("CAPTURE_GST")
DISPLAY_SINK = os.environ.get("DISPLAY_SINK")

MODEL_PATH = os.environ.get(
    "MODEL",
    "/app/src/models/lite-model_ssd_mobilenet_v1_1_metadata_2.tflite"
)
LABELMAP_PATH = os.environ.get("LABELMAP", "/app/src/labelmap.txt")


# ── Helpers ──────────────────────────────────────────────────────────

def find_video_by_name(name_substr):
    """
    Find a /dev/videoN device whose sysfs 'name' contains name_substr.
    Returns the first match (lowest node number), or None.
    """
    for dev in sorted(glob.glob("/dev/video*"),
                      key=lambda d: int(d.replace("/dev/video", ""))):
        sysname_path = f"/sys/class/video4linux/{os.path.basename(dev)}/name"
        try:
            with open(sysname_path) as f:
                card_name = f.read().strip()
            if name_substr.lower() in card_name.lower():
                return dev
        except Exception:
            pass
    return None


def find_usb_camera():
    """
    Find a USB (UVC) video capture device by checking the sysfs device tree.
    A USB camera's sysfs path contains '/usb' in its realpath.
    Returns the first capture-capable USB video device, or None.
    """
    for dev in sorted(glob.glob("/dev/video*"),
                      key=lambda d: int(d.replace("/dev/video", ""))):
        basename = os.path.basename(dev)
        sysfs_dir = f"/sys/class/video4linux/{basename}"
        try:
            real = os.path.realpath(sysfs_dir)
            if "/usb" not in real:
                continue
            # Check it's a capture device (index file = 0 for first node)
            idx_file = os.path.join(sysfs_dir, "index")
            if os.path.exists(idx_file):
                with open(idx_file) as fh:
                    idx = fh.read().strip()
                if idx != "0":
                    continue
            name = ""
            name_file = os.path.join(sysfs_dir, "name")
            if os.path.exists(name_file):
                with open(name_file) as fh:
                    name = fh.read().strip()
            print(f"  Found USB camera: {dev} ({name})", flush=True)
            return dev
        except Exception:
            pass
    return None


def probe_video_devices():
    """List every /dev/videoN with card name and capture formats."""
    print("--- V4L2 device probe ---", flush=True)
    for dev in sorted(glob.glob("/dev/video*")):
        try:
            out = subprocess.check_output(
                ["v4l2-ctl", "--device", dev, "--all", "--list-formats-ext"],
                stderr=subprocess.STDOUT, timeout=3
            ).decode(errors="replace")
            is_capture = "Video Capture" in out
            name_line = next(
                (l for l in out.splitlines() if "Card type" in l), ""
            )
            formats = [l.strip() for l in out.splitlines()
                       if "Pixel Format" in l or "Size:" in l or "Interval:" in l]
            print(f"  {dev}  capture={is_capture}  {name_line.strip()}", flush=True)
            for f in formats[:12]:
                print(f"    {f}", flush=True)
        except FileNotFoundError:
            name = ""
            try:
                sysname = f"/sys/class/video4linux/{os.path.basename(dev)}/name"
                with open(sysname) as fh:
                    name = fh.read().strip()
            except Exception:
                pass
            print(f"  {dev}  {name}  (v4l2-ctl not available)", flush=True)
        except Exception as e:
            print(f"  {dev}  probe failed: {e}", flush=True)
    print("--- end device probe ---", flush=True)


def detect_display_sink():
    """Pick DRM/KMS first (Luna has no fbdev), then fall back to fakesink."""
    drm_nodes = sorted(glob.glob("/dev/dri/card*"))
    if drm_nodes:
        # Detect the DRM driver name from sysfs
        driver_name = None
        for card in drm_nodes:
            card_base = os.path.basename(card)  # e.g. "card0"
            uevent_path = f"/sys/class/drm/{card_base}/device/uevent"
            try:
                with open(uevent_path) as f:
                    for line in f:
                        if line.startswith("DRIVER="):
                            driver_name = line.strip().split("=", 1)[1]
                            break
                if driver_name:
                    break
            except Exception:
                continue
        sink = "kmssink sync=false"
        if driver_name:
            sink = f"kmssink driver-name={driver_name} sync=false"
            print(f"DRM driver detected: {driver_name}", flush=True)
        return sink
    if os.path.exists("/dev/fb0"):
        return "fbdevsink sync=false"
    return "fakesink"


class GstDisplayWriter:
    """
    Display sink that pipes raw BGR frames to a gst-launch-1.0 subprocess.
    Works regardless of whether OpenCV was built with GStreamer support.
    """

    def __init__(self, width, height, framerate, sink="kmssink sync=false"):
        frame_size = width * height * 3  # BGR = 3 bytes/pixel
        pipeline_str = (
            f"fdsrc fd=0 blocksize={frame_size} "
            f"! rawvideoparse format=bgr width={width} height={height} "
            f"  framerate={framerate}/1 "
            f"! queue leaky=downstream max-size-buffers=1 "
            f"! videoconvert "
            f"! {sink}"
        )
        print(f"Display pipeline: gst-launch-1.0 {pipeline_str}", flush=True)
        try:
            self._proc = subprocess.Popen(
                ["gst-launch-1.0", "-q"] + pipeline_str.split(),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            self._ok = True
            print("GStreamer display subprocess started.", flush=True)
        except FileNotFoundError:
            print("WARNING: gst-launch-1.0 not found, display disabled.",
                  flush=True)
            self._proc = None
            self._ok = False

    @property
    def is_open(self):
        return self._ok and self._proc is not None and self._proc.poll() is None

    def write(self, frame):
        """Write a BGR numpy frame to the display pipeline."""
        if not self.is_open:
            return
        try:
            self._proc.stdin.write(frame.tobytes())
        except BrokenPipeError:
            stderr = self._proc.stderr.read().decode(errors="replace")
            print(f"Display pipe broken: {stderr[:300]}", flush=True)
            self._ok = False

    def release(self):
        if self._proc is not None:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
            self._proc.wait(timeout=5)
            self._proc = None


def detect_capture_format(device):
    """
    Returns the best pixel format string advertised by the device:
      'MJPG'  -> USB webcam with MJPEG
      'YUYV'  -> USB webcam with raw YUV
      'NV12'  -> ISP / scaler output
      'RGB3'  -> ISP scaler RGB
      None    -> unknown / v4l2-ctl not available
    """
    preferred = ["MJPG", "NV12", "YUYV", "YU12", "RGB3"]
    try:
        out = subprocess.check_output(
            ["v4l2-ctl", "--device", device, "--list-formats"],
            stderr=subprocess.STDOUT, timeout=3
        ).decode(errors="replace")
        for fmt in preferred:
            if fmt in out:
                return fmt
    except FileNotFoundError:
        # v4l2-ctl not installed — probe via sysfs/ioctl as fallback
        # For USB cameras, MJPG is almost always available and preferred.
        # Check if device is a USB camera by its sysfs path.
        try:
            basename = os.path.basename(device)
            real = os.path.realpath(f"/sys/class/video4linux/{basename}")
            if "/usb" in real:
                print(f"  USB camera detected, assuming MJPG format", flush=True)
                return "MJPG"
        except Exception:
            pass
    except Exception:
        pass
    return None


def build_capture_pipeline(device):
    """Build a GStreamer pipeline string for capturing from `device`.
    NOTE: Only used when OpenCV has GStreamer support (CAP_GSTREAMER).
    The pip opencv-python-headless does NOT include GStreamer.
    """
    if CAPTURE_GST:
        return CAPTURE_GST

    fmt = detect_capture_format(device)
    print(f"Detected capture format for {device}: {fmt}", flush=True)

    w = CAPTURE_RESOLUTION_X
    h = CAPTURE_RESOLUTION_Y
    fps = CAPTURE_FRAMERATE

    if fmt == "MJPG":
        return (
            f'v4l2src device={device} '
            f'! image/jpeg,width={w},height={h},framerate={fps}/1 '
            f'! jpegdec '
            f'! videoconvert '
            f'! video/x-raw,format=BGR '
            f'! appsink drop=1 max-buffers=1'
        )
    elif fmt in ("NV12", "YU12", "YUYV"):
        return (
            f'v4l2src device={device} '
            f'! video/x-raw,format={fmt},width={w},height={h} '
            f'! videoconvert '
            f'! video/x-raw,format=BGR '
            f'! appsink drop=1 max-buffers=1'
        )
    elif fmt == "RGB3":
        return (
            f'v4l2src device={device} '
            f'! video/x-raw,format=RGB,width={w},height={h} '
            f'! videoconvert '
            f'! video/x-raw,format=BGR '
            f'! appsink drop=1 max-buffers=1'
        )
    else:
        return (
            f'v4l2src device={device} '
            f'! videoconvert '
            f'! video/x-raw,format=BGR,width={w},height={h} '
            f'! appsink drop=1 max-buffers=1'
        )


def open_capture(device):
    """
    Open a capture source.  Tries in order:
      1. GStreamer pipeline  (if CAPTURE_GST is set or OpenCV has GStreamer)
      2. V4L2 direct  (always works with opencv-python-headless)
    Returns (cv2.VideoCapture, backend_name) or (None, "").
    """
    # If user explicitly provided a GStreamer pipeline, try it first
    if CAPTURE_GST:
        cap = cv2.VideoCapture(CAPTURE_GST, cv2.CAP_GSTREAMER)
        if cap.isOpened():
            return cap, "GStreamer (user pipeline)"

    # Try GStreamer pipeline (works only if OpenCV was built with GStreamer)
    gst_pipeline = build_capture_pipeline(device)
    cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
    if cap.isOpened():
        return cap, "GStreamer"

    # Fallback: V4L2 direct capture via OpenCV
    print("GStreamer capture not available (OpenCV built without GStreamer), "
          "using V4L2 direct.", flush=True)
    cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_RESOLUTION_X)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_RESOLUTION_Y)
        cap.set(cv2.CAP_PROP_FPS, CAPTURE_FRAMERATE)
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"V4L2 opened: {actual_w}x{actual_h} @ {actual_fps:.1f} fps",
              flush=True)
        return cap, "V4L2"

    return None, ""


# ── Drawing ──────────────────────────────────────────────────────────

def draw_bounding_boxes(img, labels, x1, x2, y1, y2, object_class):
    box_colors = [
        (254, 153, 143), (253, 156, 104), (253, 157, 13), (252, 204, 26),
        (254, 254, 51), (178, 215, 50), (118, 200, 60), (30, 71, 87),
        (1, 48, 178), (59, 31, 183), (109, 1, 142), (129, 14, 64),
    ]
    text_colors = [
        (0, 0, 0), (0, 0, 0), (0, 0, 0), (0, 0, 0),
        (0, 0, 0), (0, 0, 0), (0, 0, 0), (255, 255, 255),
        (255, 255, 255), (255, 255, 255), (255, 255, 255), (255, 255, 255),
    ]

    cv2.rectangle(img, (x2, y2), (x1, y1),
                  box_colors[object_class % len(box_colors)], 2)
    cv2.rectangle(img, (x1 + len(labels[object_class]) * 10, y1 + 15),
                  (x1, y1),
                  box_colors[object_class % len(box_colors)], -1)
    cv2.putText(img, labels[object_class], (x1, y1 + 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                text_colors[object_class % len(text_colors)], 1, cv2.LINE_AA)


# ── Main ─────────────────────────────────────────────────────────────

def main():
    global CAPTURE_DEVICE

    probe_video_devices()

    # Auto-detect capture device if not explicitly set
    if not CAPTURE_DEVICE:
        # 1. Try USB webcam (UVC cameras live under /sys/.../usb/...)
        usb_cam = find_usb_camera()
        if usb_cam:
            print(f"Auto-detected USB camera: {usb_cam}", flush=True)
            CAPTURE_DEVICE = usb_cam
        else:
            # 2. Try ISP scaler node (SL1680: "scaler.65517" etc.)
            scaler = find_video_by_name("scaler")
            if scaler:
                print(f"Auto-detected ISP scaler node: {scaler}", flush=True)
                CAPTURE_DEVICE = scaler
            else:
                # 3. Try HDMI RX ("syna-hrx")
                hrx = find_video_by_name("syna-hrx")
                if hrx:
                    print(f"Auto-detected HDMI RX node: {hrx}", flush=True)
                    CAPTURE_DEVICE = hrx
                else:
                    # 4. Fallback
                    CAPTURE_DEVICE = "/dev/video0"
                    print("WARNING: could not auto-detect capture node, "
                          f"using {CAPTURE_DEVICE}", flush=True)

    print(f"Using capture device: {CAPTURE_DEVICE}", flush=True)

    # ── Load TFLite interpreter ──
    if USE_HW_ACCELERATED_INFERENCE:
        print(f"Loading VX delegate from {TFLITE_VX_DELEGATE}", flush=True)
        delegates = [tf.load_delegate(TFLITE_VX_DELEGATE)]
        print("VX delegate loaded — NPU inference enabled.", flush=True)
    else:
        delegates = []
        print("Running CPU-only inference (no VX delegate).", flush=True)

    with open(LABELMAP_PATH, "r") as f:
        labels = f.read().splitlines()

    interpreter = tf.Interpreter(model_path=MODEL_PATH,
                                 experimental_delegates=delegates)
    interpreter.allocate_tensors()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()
    input_size = input_details[0]["shape"][1]

    print(f"Model loaded: input_size={input_size}, "
          f"input_dtype={input_details[0]['dtype']}", flush=True)

    # ── Open capture pipeline ──
    cap, backend = open_capture(CAPTURE_DEVICE)

    if cap is None or not cap.isOpened():
        print("ERROR: could not open capture device. "
              "Check CAPTURE_DEVICE / CAPTURE_GST.", flush=True)
        sys.exit(1)

    print(f"Capture opened via {backend}", flush=True)

    print("Waiting for first frame...", flush=True)
    for _ in range(30):
        ret, frame = cap.read()
        if ret and frame is not None:
            print("First frame received.", flush=True)
            break
    else:
        print("ERROR: no frame received in 30 attempts.", flush=True)
        cap.release()
        sys.exit(1)

    # ── Open display pipeline ──
    sink = DISPLAY_SINK or detect_display_sink()
    print(f"Display sink: {sink}", flush=True)

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = GstDisplayWriter(actual_w, actual_h, CAPTURE_FRAMERATE, sink)
    if not writer.is_open:
        print("WARNING: display not available. "
              "Running headless (inference only).", flush=True)
        writer = None

    # ── Inference loop ──
    image_original = frame
    frame_count = 0
    while cap.isOpened():
        height1 = image_original.shape[0]
        width1 = image_original.shape[1]

        image = cv2.resize(
            image_original,
            (input_size, int(input_size * height1 / width1)),
            interpolation=cv2.INTER_NEAREST,
        )
        height2 = image.shape[0]
        scale = height1 / height2
        border_top = int((input_size - height2) / 2)
        image = cv2.copyMakeBorder(
            image,
            border_top,
            input_size - height2 - border_top,
            0, 0,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )

        inp = np.array(
            [cv2.cvtColor(image, cv2.COLOR_BGR2RGB)], dtype=np.uint8
        )
        interpreter.set_tensor(input_details[0]["index"], inp)

        t1 = time()
        interpreter.invoke()
        t2 = time()

        locations = (
            interpreter.get_tensor(output_details[0]["index"])[0] * width1
        ).astype(int)
        locations[locations < 0] = 0
        locations[locations > width1] = width1
        classes = interpreter.get_tensor(
            output_details[1]["index"]
        )[0].astype(int)
        scores = interpreter.get_tensor(output_details[2]["index"])[0]
        n_detections = interpreter.get_tensor(
            output_details[3]["index"]
        )[0].astype(int)

        img = image_original
        for i in range(n_detections):
            if scores[i] > MINIMUM_SCORE:
                y1 = locations[i, 0] - int(border_top * scale)
                x1 = locations[i, 1]
                y2 = locations[i, 2] - int(border_top * scale)
                x2 = locations[i, 3]
                draw_bounding_boxes(img, labels, x1, x2, y1, y2, classes[i])

        cv2.rectangle(img, (0, 0), (130, 20), (255, 0, 0), -1)
        cv2.putText(
            img,
            "inf time: %.3fs" % (t2 - t1),
            (0, 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        writer.write(img) if writer else None

        frame_count += 1
        if frame_count % 100 == 0:
            print(f"[frame {frame_count}] inf={t2-t1:.3f}s  "
                  f"detections={n_detections}", flush=True)

        ret, image_original = cap.read()
        if not ret or image_original is None:
            break

    cap.release()
    if writer:
        writer.release()
    print(f"Exiting after {frame_count} frames.", flush=True)


if __name__ == "__main__":
    main()
