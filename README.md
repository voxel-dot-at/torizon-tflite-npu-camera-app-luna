# tflite-npu-camera-app-luna

Camera-based SSD object detection on **Luna SL1680** (Synaptics Dolphin SoC, Torizon OS).

Uses the **SyNAP NPU** via TFLite VX delegate for hardware-accelerated inference.

## Architecture

```
voxeldotat/tflite-npu-base-luna:latest   ← base (TFLite, VX delegate, SyNAP, OpenCV, GStreamer)
  └── voxeldotat/tflite-npu-camera-app-luna:latest   ← this image (app.py + model)
```

## Detection pipeline

1. Capture via GStreamer v4l2src (auto-detects scaler / HDMI RX / USB webcam)
2. Resize to model input, letterbox pad
3. BGR → RGB, uint8 input tensor
4. Invoke interpreter with VX delegate (NPU) or CPU
5. Decode SSD outputs: locations, classes, scores
6. Draw bounding boxes + inference time overlay
7. Display via GStreamer kmssink (DRM/KMS)


## Environment variables

| Variable | Default | Description |
|---|---|---|
| `CAPTURE_DEVICE` | auto-detect | V4L2 device node |
| `CAPTURE_RESOLUTION_X` | `640` | Capture width |
| `CAPTURE_RESOLUTION_Y` | `480` | Capture height |
| `CAPTURE_FRAMERATE` | `30` | Capture framerate |
| `MINIMUM_SCORE` | `0.55` | Detection confidence threshold |
| `USE_HW_ACCELERATED_INFERENCE` | `1` | Set to load VX delegate (NPU) |
| `TFLITE_VX_DELEGATE` | `/usr/lib/aarch64-linux-gnu/libvx_delegate.so` | Delegate .so path |
| `MODEL` | bundled SSD MobileNet v1 | TFLite model path |
| `LABELMAP` | bundled COCO labelmap | Label map path |
| `CAPTURE_GST` | auto-built | Override full GStreamer capture pipeline |
| `DISPLAY_SINK` | auto-detect | Override GStreamer display sink |

## Build

```bash
docker build --network=host -t <DOCKERHUB_USERNAME>/tflite-npu-camera-app-luna:latest .

# Push to Docker Hub
docker push <DOCKERHUB_USERNAME>//tflite-npu-camera-app-luna:latest
```

## Run

```bash
docker compose up
```

Or manually:

```bash
docker run --rm -it --privileged \
  -v /dev:/dev -v /dev/dri:/dev/dri -v /tmp:/tmp -v /run/udev:/run/udev \
  -e USE_HW_ACCELERATED_INFERENCE=1 \
  -e MINIMUM_SCORE=0.55 \
  <DOCKERHUB_USERNAME>/tflite-npu-camera-app-luna:latest
```

## Model

`lite-model_ssd_mobilenet_v1_1_metadata_2.tflite` — COCO 90-class SSD MobileNet v1.
