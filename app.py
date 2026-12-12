import io
import os
import logging
import torch
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image
from torchvision import transforms
from transformers import AutoModelForImageClassification

BASE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE, "model")
TEMPLATE_PATH = os.path.join(BASE, "templates", "index.html")

logging.basicConfig(
    filename=os.path.join(BASE, "app.log"),
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger("oral-app")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = AutoModelForImageClassification.from_pretrained(MODEL_DIR, local_files_only=True).to(device).eval()
labels = model.config.id2label
log.info("Model loaded on %s, classes=%s", device, list(labels.values()))

LOW_CONF_THRESHOLD = 70.0
MAX_FILE_SIZE = 10 * 1024 * 1024

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = FastAPI(title="OralScan AI")


@app.get("/", response_class=HTMLResponse)
async def index():
    with open(TEMPLATE_PATH, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/health")
async def health():
    return {"status": "ok", "device": str(device), "classes": list(labels.values())}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()

    if not contents:
        log.warning("Predict request without file")
        return JSONResponse(status_code=400, content={"error": "No image received."})

    if len(contents) > MAX_FILE_SIZE:
        log.warning("Image rejected: larger than 10 MB")
        return JSONResponse(status_code=413, content={"error": "Image is too large. Use a photo under 10 MB."})

    try:
        img = Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception:
        log.warning("Invalid image file received")
        return JSONResponse(status_code=400, content={"error": "Invalid image file. Use a JPG or PNG photo."})

    try:
        x = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(pixel_values=x).logits
        probs = torch.softmax(logits, dim=1)[0].cpu().tolist()
    except Exception:
        log.exception("Prediction failed")
        return JSONResponse(status_code=500, content={"error": "Prediction failed on the server."})

    best = probs.index(max(probs))
    confidence = round(probs[best] * 100, 2)
    log.info("Prediction=%s confidence=%.2f low_conf=%s", labels[best], confidence, confidence < LOW_CONF_THRESHOLD)

    return {
        "prediction": labels[best],
        "confidence": confidence,
        "low_confidence": confidence < LOW_CONF_THRESHOLD,
        "probabilities": {labels[i]: round(p * 100, 2) for i, p in enumerate(probs)},
    }