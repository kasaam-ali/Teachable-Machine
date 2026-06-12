from fastapi import FastAPI, UploadFile, File, Form
from typing import List
from fastapi.responses import StreamingResponse
import time
import json
import os
import uuid
import torch
from torchvision import transforms, models
from PIL import Image
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression

app = FastAPI()

DATASET_DIR = "dataset"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

backbone = models.mobilenet_v3_small(weights="IMAGENET1K_V1")
backbone.classifier = torch.nn.Identity()
backbone.to(device)
backbone.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

def extract_features(image_path):
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        features = backbone(tensor)

    return features.cpu().numpy().flatten()


@app.get("/")
def home():
    return {"message": "Backend is alive! 🚀"}


@app.get("/health")
def health():
    return {
        'status': 'online',
        'message': 'Backend is running!',
        'model_ready': os.path.exists('model.pkl')
    }


@app.get("/dataset-stats")
def dataset_stats():
    if not os.path.exists(DATASET_DIR):
        return {"classes": [], "total_images": 0}

    stats = []
    total = 0

    for folder in os.listdir(DATASET_DIR):
        path = os.path.join(DATASET_DIR, folder)
        if os.path.isdir(path):
            images = [
                f for f in os.listdir(path)
                if f.lower().endswith(('.jpg', '.jpeg', '.png'))
            ]
            count = len(images)
            total += count
            stats.append({
                "class_name": folder,
                "image_count": count,
                "status": "ready" if count >= 3 else "low"
            })

    return {
        "classes": stats,
        "total_images": total
    }


@app.post("/upload-sample")
async def upload_sample(
    class_name: str = Form(...),
    files: List[UploadFile] = File(...)
):
    class_folder = os.path.join(DATASET_DIR, class_name.strip().lower())

    if not os.path.exists(class_folder):
        os.makedirs(class_folder)

    saved_files = []

    for file in files:
        extension = file.filename.split(".")[-1]
        unique_name = f"{uuid.uuid4()}.{extension}"

        save_path = os.path.join(class_folder, unique_name)

        contents = await file.read()

        with open(save_path, "wb") as f:
            f.write(contents)

        saved_files.append(unique_name)

    return {
        "message": f"{len(saved_files)} images saved!",
        "class": class_name,
        "files": saved_files
    }


@app.post("/train")
def train_model():

    def generate_logs():
        yield f"data: 🔄 Training started...\n\n"
        time.sleep(0.3)

        if not os.path.exists(DATASET_DIR):
            yield f"data: ❌ Dataset directory not found!\n\n"
            return

        classes = [
            folder for folder in os.listdir(DATASET_DIR)
            if os.path.isdir(os.path.join(DATASET_DIR, folder))
        ]

        if len(classes) < 2:
            yield f"data: ❌ ERROR: At least 2 classes are required!\n\n"
            return

        yield f"data: 📂 Classes found: {', '.join(classes)}\n\n"
        time.sleep(0.3)

        X = []
        Y = []

        for class_name in classes:
            class_folder = os.path.join(DATASET_DIR, class_name)
            images = os.listdir(class_folder)

            if len(images) < 2:
                yield f"data: ❌ ERROR: {class_name.upper()} must contain at least 2 images!\n\n"
                return

            yield f"data: 🖼️ {class_name.upper()} → {len(images)} images found!\n\n"
            time.sleep(0.3)

            for img in images:
                img_path = os.path.join(class_folder, img)
                try:
                    features = extract_features(img_path)
                    X.append(features)
                    Y.append(class_name)
                except Exception as e:
                    yield f"data: ⚠️ Skipped corrupted file: {img}\n\n"

            yield f"data: ✅ {class_name.upper()} → Features extracted successfully!\n\n"
            time.sleep(0.3)

        yield f"data: 🧠 Training LogisticRegression classifier model...\n\n"
        time.sleep(0.5)

        model = LogisticRegression(max_iter=1000)
        model.fit(np.array(X), np.array(Y))

        yield f"data: 💾 Saving trained model to disk...\n\n"
        time.sleep(0.3)

        with open("model.pkl", "wb") as f:
            pickle.dump({"model": model, "classes": classes}, f)

        result = json.dumps({
            "message": "Model trained successfully! ✅",
            "classes": classes,
            "total_images": len(X)
        })
        yield f"data: ✅ Training complete! {len(X)} images parsed across {len(classes)} classes.\n\n"
        time.sleep(0.3)
        yield f"data: DONE:{result}\n\n"

    return StreamingResponse(
        generate_logs(),
        media_type="text/event-stream"
    )


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not os.path.exists("model.pkl"):
        return {"error": 'Please First Train the model!'}
        
    with open('model.pkl', 'rb') as f:
        model_data = pickle.load(f)
        
    classes = model_data['classes']
    model = model_data['model']
    
    temp_path = f'temp_{uuid.uuid4()}.jpg'
    contents = await file.read()
    with open(temp_path, 'wb') as f:
        f.write(contents)
        
    try:
        features = extract_features(temp_path)
    except Exception as e:
        return {"message": "Image is not valid!"}
    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
    features_2d = features.reshape(1, -1)
    prediction = model.predict(features_2d)[0]
    probability = model.predict_proba(features_2d)[0]
    
    confidence_score = {}
    for cls, prob in zip(model.classes_, probability):
        confidence_score[cls] = round(float(prob) * 100, 2)
        
    return {
        "prediction": prediction,
        "confidence": confidence_score,
        "top_class": prediction,
        "top_score": round(float(max(probability)) * 100, 2)
    }