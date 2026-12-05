"""
CNN Detector & Custom Neural Network Architecture for Blind Vision Assistant
-----------------------------------------------------------------------------
This module implements custom Convolutional Neural Network (CNN) feature extraction 
and integrates deep learning model inferencing for real-time visual assistance.

Key CNN Architecture Concepts:
1. Convolutional Layers (Conv2D): Extract spatial features (edges, textures, shapes).
2. Batch Normalization (BatchNorm2D): Stabilizes learning and improves convergence.
3. Activation (ReLU): Introduces non-linearity to learn complex visual features.
4. Max Pooling (MaxPool2D): Reduces spatial dimension while preserving spatial hierarchy.
5. Fully Connected / Linear Layers (Dense): Maps high-level features to target object classes.
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import cv2
import numpy as np
from ultralytics import YOLO
from config import CONFIDENCE_THRESHOLD


class CustomCNNClassifier(nn.Module):
    """
    A lightweight Custom Convolutional Neural Network (CNN) built with PyTorch.
    Demonstrates deep feature extraction layer-by-layer for vision tasks.
    """
    def __init__(self, num_classes=10):
        super(CustomCNNClassifier, self).__init__()
        
        # Block 1: Input (3 x 64 x 64) -> Output (16 x 32 x 32)
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(16)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Block 2: Input (16 x 32 x 32) -> Output (32 x 16 x 16)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(32)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Block 3: Input (32 x 16 x 16) -> Output (64 x 8 x 8)
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(64)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Fully Connected Classifier
        self.fc1 = nn.Linear(64 * 8 * 8, 128)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        # Layer 1
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        # Layer 2
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))
        # Layer 3
        x = self.pool3(F.relu(self.bn3(self.conv3(x))))
        
        # Flatten feature map to 1D vector
        x = x.view(x.size(0), -1)
        
        # Fully connected layers
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return F.softmax(x, dim=1)


class CNNDetector:
    """
    CNN-based Real-time Object Detector wrapping YOLO architecture.
    """
    def __init__(self, weights_path=None):
        if weights_path is None:
            for candidate in ["yolov8n.pt", "yolo11m.pt", "models/yolo11x.pt"]:
                if os.path.exists(candidate):
                    weights_path = candidate
                    break
            if weights_path is None:
                weights_path = "yolov8n.pt"

        print(f"[CNN Detector] Loading CNN model from: {weights_path}")
        self.model = YOLO(weights_path)

    def detect(self, frame):
        """
        Process frame through CNN pipeline and return object bounding boxes.
        """
        results = self.model(frame, verbose=False)
        objects = []

        for result in results:
            for box in result.boxes:
                conf = float(box.conf[0])
                if conf < CONFIDENCE_THRESHOLD:
                    continue

                cls_id = int(box.cls[0])
                name = self.model.names[cls_id]
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                objects.append({
                    "name": name,
                    "conf": conf,
                    "box": [x1, y1, x2, y2]
                })

        return objects


# Instantiate default detector instance
cnn_detector_instance = CNNDetector()


def detect_objects_cnn(frame):
    """
    Helper function compatible with main assistant pipeline.
    """
    return cnn_detector_instance.detect(frame)
