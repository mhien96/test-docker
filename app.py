# app.py
from flask import Flask, request, jsonify
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
import io

app = Flask(__name__)
app.config["DEBUG"] = True

# --------- Config ----------
MODEL_PATH = "best_cifar10_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ('plane', 'car', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck')
TOPK = 3

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

def build_model():
    """
    Tạo kiến trúc model đúng như lúc bạn train.
    Nếu efficientnet không có trên torchvision của bạn, fallback sang mobilenet.
    """
    try:
        model = models.efficientnet_b0(pretrained=False)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    except Exception as e:
        # fallback
        model = models.mobilenet_v2(pretrained=False)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(CLASSES))
    return model

def load_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model file not found at '{path}'. Please place the .pth file here.")
    model = build_model()
    state = torch.load(path, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    return model

# Try loading model at startup (so server fails early if model missing)
try:
    MODEL = load_model(MODEL_PATH)
    print(f"Loaded model '{MODEL_PATH}' on {DEVICE}")
except Exception as e:
    MODEL = None
    print("Warning: model not loaded:", e)

@app.route("/", methods=["GET"])
def home():
    if MODEL is None:
        return jsonify({"status": "ok", "model_loaded": False, "message": "Model not loaded. Check server logs."})
    return jsonify({"status": "ok", "model_loaded": True})

@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Form-data key: "file" (type=file)
    """
    if MODEL is None:
        return jsonify({"error": "Model not loaded on server."}), 500

    if "file" not in request.files:
        return jsonify({"error": "No file part named 'file' in the request"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        image_bytes = file.read()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Cannot open image. {e}"}), 400

    # preprocess
    img_t = transform(img).unsqueeze(0).to(DEVICE)  # (1, C, H, W)

    with torch.no_grad():
        outputs = MODEL(img_t)
        probs = F.softmax(outputs, dim=1)
        topk_vals, topk_indices = torch.topk(probs, k=min(TOPK, probs.size(1)), dim=1)

    results = []
    for val, idx in zip(topk_vals[0].tolist(), topk_indices[0].tolist()):
        results.append({"label": CLASSES[idx], "score": float(val)})

    return jsonify({
        "predictions": results
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=9000, debug=True)
