"""
CNN Model Evaluation & Metrics Benchmark Module
------------------------------------------------
Calculates evaluation metrics (Precision, Recall, mAP50, mAP50-95, Confusion Matrix)
for the CNN object detection model.
"""

import os
from ultralytics import YOLO

def evaluate_cnn_model(model_path=None):
    if model_path is None:
        for candidate in ["yolov8n.pt", "yolo11m.pt", "models/yolo11x.pt"]:
            if os.path.exists(candidate):
                model_path = candidate
                break
        if model_path is None:
            model_path = "yolov8n.pt"

    print("=" * 65)
    print(f"  RUNNING CNN MODEL EVALUATION ON MODEL: {model_path}")
    print("=" * 65)

    # Load model
    model = YOLO(model_path)

    # Run validation benchmark (using coco128 benchmark dataset with 128 images)
    print("\n[1/2] Computing validation metrics on COCO128 dataset (128 images)...")
    results = model.val(data="coco128.yaml", verbose=True)


    print("\n" + "=" * 65)
    print("                 EVALUATION METRICS MATRIX SUMMARY               ")
    print("=" * 65)
    
    # Extract core evaluation metrics
    mp = results.results_dict.get("metrics/precision(B)", 0.0)
    mr = results.results_dict.get("metrics/recall(B)", 0.0)
    map50 = results.results_dict.get("metrics/mAP50(B)", 0.0)
    map50_95 = results.results_dict.get("metrics/mAP50-95(B)", 0.0)
    
    # Calculate F1 Score: 2 * (P * R) / (P + R)
    f1_score = 2 * (mp * mr) / (mp + mr + 1e-16)

    print(f"  ► Precision (P)    : {mp * 100:.2f}%")
    print(f"  ► Recall (R)       : {mr * 100:.2f}%")
    print(f"  ► F1-Score         : {f1_score * 100:.2f}%")
    print(f"  ► mAP@50           : {map50 * 100:.2f}%")
    print(f"  ► mAP@50-95        : {map50_95 * 100:.2f}%")
    print("=" * 65)

    # Check for saved confusion matrix plots
    save_dir = getattr(results, "save_dir", "runs/detect/val")
    print(f"\n[2/2] Confusion Matrix & Evaluation plots saved to:\n  -> {os.path.abspath(save_dir)}")
    print("=" * 65)

    return results

if __name__ == "__main__":
    evaluate_cnn_model()
