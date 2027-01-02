FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/Ultralytics \
    PORT=7860

WORKDIR /app

# Minimal OS libs for OpenCV / PyTorch CPU runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Install CPU PyTorch wheels first to keep image compact on cloud PaaS
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements-deploy.txt .
RUN pip install --no-cache-dir -r requirements-deploy.txt

# Copy runtime source modules
COPY config.py detector.py action_detector.py active_tracker.py scene_analyzer.py server.py ./
COPY static ./static

# Pre-download yolov8n weights into image so cloud cold-starts are fast
RUN python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')" && chmod -R a+rwX /app

EXPOSE 7860

CMD ["sh", "-c", "uvicorn server:app --host 0.0.0.0 --port ${PORT:-7860}"]
