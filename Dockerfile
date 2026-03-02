# tflite-npu-camera-app-luna/Dockerfile
# Thin app image for Luna SL1680: app code + models on top of tflite-npu-base-luna.
# All heavy deps (TFLite, VX delegate, SyNAP, OpenCV, GStreamer) come from the base.

ARG TFLITE_NPU_BASE_IMAGE=docker.io/voxeldotat/tflite-npu-base-luna:latest
FROM ${TFLITE_NPU_BASE_IMAGE}

WORKDIR /app
COPY src /app/src

ENV PYTHONUNBUFFERED=1

# SL1680 VX delegate path (set in base, repeated here for clarity)
ENV TFLITE_VX_DELEGATE=/usr/lib/aarch64-linux-gnu/libvx_delegate.so

# Default: use NPU-accelerated inference
ENV USE_HW_ACCELERATED_INFERENCE=1

ENTRYPOINT ["python3", "-u", "/app/src/app.py"]
