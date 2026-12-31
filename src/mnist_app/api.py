import io
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException, UploadFile
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision.transforms.functional import to_tensor

from mnist_app.model import build_model

MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "mnist_mlp.pt"

state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
model = build_model(hidden=state["1.weight"].shape[0])
model.load_state_dict(state)
model.eval()

app = FastAPI()

@app.post("/predict")
def predict(file: UploadFile):
    try:
        img = Image.open(io.BytesIO(file.file.read())).convert("L")
    except UnidentifiedImageError:
        raise HTTPException(status_code=400, detail="Upload an image file")
    img = ImageOps.invert(img).resize((28, 28))  # expects dark ink on white
    with torch.no_grad():
        probs = model(to_tensor(img).unsqueeze(0)).softmax(1)[0]
    return {"digit": int(probs.argmax()), "confidence": float(probs.max())}