import cv2
from ultralytics import YOLO
from PIL import Image
import torch
import open_clip

# YOLO model
yolo = YOLO("yolo11m.pt")

# CLIP model
device = "cuda" if torch.cuda.is_available() else "cpu"

model, _, preprocess = open_clip.create_model_and_transforms(
    "ViT-B-32",
    pretrained="laion2b_s34b_b79k"
)

tokenizer = open_clip.get_tokenizer("ViT-B-32")

model = model.to(device)

labels = [
    "pen",
    "pencil",
    "marker",
    "toothbrush",
    "mobile phone",
    "remote control",
    "computer mouse",
    "keyboard",
    "water bottle",
    "book",
    "notebook",
    "laptop",
    "person"
]

text = tokenizer(labels).to(device)

cap = cv2.VideoCapture(0)

while True:

    ret, frame = cap.read()

    if not ret:
        break

    results = yolo(frame, conf=0.5)

    for box in results[0].boxes:

        x1, y1, x2, y2 = map(int, box.xyxy[0])

        crop = frame[y1:y2, x1:x2]

        if crop.size == 0:
            continue

        image = Image.fromarray(
            cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        )

        image_tensor = preprocess(image).unsqueeze(0).to(device)

        with torch.no_grad():

            image_features = model.encode_image(
                image_tensor
            )

            text_features = model.encode_text(
                text
            )

            image_features /= image_features.norm(
                dim=-1,
                keepdim=True
            )

            text_features /= text_features.norm(
                dim=-1,
                keepdim=True
            )

            similarity = (
                image_features @ text_features.T
            )

            best = similarity.argmax()

            label = labels[best]

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            label,
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

    cv2.imshow(
        "AI Glasses",
        frame
    )

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()