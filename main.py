import os
import io
import json
import torch
import torch.nn as nn
import psycopg2
import traceback
from fastapi import FastAPI, UploadFile, Form, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from torchvision import models, transforms
import torch.nn.functional as F
from dotenv import load_dotenv

load_dotenv()
app = FastAPI()

# --- 1. STATIC FILES & CORS ---
# Mounts the 'style' folder so the browser can find /style/da.css
if os.path.exists("style"):
    app.mount("/style", StaticFiles(directory="style"), name="style")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- 2. DATASET & ALLERGEN RULES (From your Sheet) ---
dataset = [
    "almond cookies", "banana smoothie", "berry parfait", "berry smoothie",
    "blueberry pancakes", "chocolate cake", "chocolate chip cookies", 
    "chocolate chip pancakes", "chocolate mousse", "cinnamon rolls", 
    "raspberry cheesecake", "s'mores", "strawberry shortcake", 
    "tiramisu", "vanilla cupcakes", "vanilla ice cream"
]

ALLERGEN_MAP = {
    "vanilla cupcakes": ["wheat", "dairy"],
    "blueberry pancakes": ["wheat", "dairy"],
    "strawberry shortcake": ["wheat", "dairy"],
    "raspberry cheesecake": ["wheat", "dairy"],
    "chocolate cake": ["wheat", "dairy", "cocoa"],
    "chocolate chip pancakes": ["wheat", "dairy", "cocoa"],
    "almond cookies": ["almonds", "wheat", "dairy"],
    "chocolate chip cookies": ["wheat", "dairy"],
    "cinnamon rolls": ["wheat", "dairy"],
    "s'mores": ["wheat", "dairy"],
    "vanilla ice cream": ["milk"],
    "chocolate mousse": ["dairy"],
    "tiramisu": ["wheat", "dairy"],
    "berry parfait": ["dairy"],
    "berry smoothie": ["dairy"],
    "banana smoothie": ["dairy"]
}

# --- 3. MODEL LOADING (ResNet-18) ---
MODEL_PATH = "models/food_model.pth"
device = torch.device("cpu")

def get_model():
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, len(dataset))
    return m

model = get_model()
if os.path.exists(MODEL_PATH) and os.path.getsize(MODEL_PATH) > 0:
    try:
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
        model.eval()
        print("✅ ResNet-18 Model loaded successfully!")
    except Exception as e:
        print(f"❌ Error loading model: {e}")
else:
    print("❌ Model file not found. Please run train_model.py first.")

# --- 4. BLACKLIST LOGIC ---
INVALID_FILE = "invalid.json"

def get_invalid():
    try:
        with open(INVALID_FILE, "r") as f:
            return set(json.load(f))
    except:
        return set()

def save_invalid(data):
    with open(INVALID_FILE, "w") as f:
        json.dump(list(data), f)

# --- 5. PREDICTION CORE ---
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

async def run_prediction_flow(file: UploadFile, allergies_str: str, user_confirm: str = None):
    # If user manually typed a correction, use that instead of AI
    if user_confirm and user_confirm.strip():
        predicted_dish = user_confirm.lower().strip()
        confidence = 100.0
    else:
        # AI Prediction
        await file.seek(0)
        img_bytes = await file.read()
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        tensor = preprocess(img).unsqueeze(0)

        with torch.no_grad():
            outputs = model(tensor)
            probs = F.softmax(outputs[0], dim=0).numpy()

        # Skip blacklisted results
        invalid_list = get_invalid()
        scores = [(dataset[i], -1.0 if dataset[i] in invalid_list else probs[i]) for i in range(len(dataset))]
        scores.sort(key=lambda x: x[1], reverse=True)
        predicted_dish, confidence = scores[0][0], float(scores[0][1]) * 100

    # Safety Logic
    ingredients = ALLERGEN_MAP.get(predicted_dish, [])
    user_list = [a.strip().lower() for a in allergies_str.split(",")]
    
    # Link Milk and Dairy
    if "dairy" in user_list: user_list.append("milk")
    if "milk" in user_list: user_list.append("dairy")

    found = [ing for ing in ingredients if ing in user_list]

    return {
        "predicted_dish": predicted_dish,
        "confidence": round(confidence, 2),
        "status": "SAFE" if not found else "NOT SAFE",
        "allergens_found": found,
        "ingredients": ingredients
    }

# --- 6. ROUTES ---
@app.get("/", response_class=HTMLResponse)
async def index():
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return f.read()

@app.post("/check-food")
async def check_food(
    allergies: str = Form(...),
    user_confirm: str = Form(None),
    file: UploadFile = File(...)
):
    return await run_prediction_flow(file, allergies, user_confirm)

@app.post("/wrong-prediction")
async def wrong_prediction(
    prediction: str = Form(...),
    allergies: str = Form(...),
    file: UploadFile = File(...)
):
    inv = get_invalid()
    inv.add(prediction)
    save_invalid(inv)
    # Re-run without the user_confirm override to get the next best AI guess
    return await run_prediction_flow(file, allergies)