import os
import io
import csv
import traceback

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
from pydantic import BaseModel

from fastapi import FastAPI, UploadFile, Form, File, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from starlette.staticfiles import StaticFiles
from dotenv import load_dotenv
from camera import live_cam

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

load_dotenv()
app = FastAPI()

# ── Static files & templates ────────────────────────────────────────
if os.path.exists("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")
if os.path.exists("style"):
    app.mount("/style", StaticFiles(directory="style"), name="style")

templates = Jinja2Templates(directory="templates")

# ── CORS ────────────────────────────────────────────────────────────
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load dataset from CSV ───────────────────────────────────────────
DATASET_PATH = "dataset.csv"

def load_dish_data(path=DATASET_PATH):
    """
    Reads dataset.csv and returns:
      - class_names: list of dish names (used as model class labels)
      - dish_data:   dict mapping dish_name -> {ingredients, allergens}
    Expected CSV columns: Food Product, Main Ingredient, Sweetener,
                          Fat/Oil, Seasoning, Allergens
    """
    class_names = []
    dish_data = {}

    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            name = row.get("Food Product", "").strip().lower()
            if not name:
                continue

            # Collect ingredients from relevant columns
            ingredients = []
            for field in ["Main Ingredient", "Sweetener", "Fat/Oil", "Seasoning"]:
                value = row.get(field, "").strip()
                if not value or value.lower() == "none":
                    continue
                for item in value.split(","):
                    item = item.strip().lower()
                    if item and item != "none":
                        ingredients.append(item)

            # Collect declared allergens
            allergens = []
            allergen_field = row.get("Allergens", "").strip()
            if allergen_field:
                for item in allergen_field.split(","):
                    item = item.strip().lower()
                    if item:
                        allergens.append(item)

            class_names.append(name)
            dish_data[name] = {
                "ingredients": sorted(set(ingredients)),
                "allergens":   sorted(set(allergens))
            }

    return class_names, dish_data

CLASS_NAMES, DISH_DATA = load_dish_data()
print(f"Loaded {len(CLASS_NAMES)} dishes from {DATASET_PATH}")

# ── Model ───────────────────────────────────────────────────────────
MODEL_PATH = "models/food_model.pth"
device = torch.device("cpu")

# AFTER — reads class count directly from the saved checkpoint
if os.path.exists(MODEL_PATH):
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    # fc.bias shape tells us exactly how many classes the model was trained on
    num_classes_in_model = checkpoint["fc.bias"].shape[0]

    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes_in_model)
    model.load_state_dict(checkpoint)
    model.eval()
    print(f"Model loaded: {num_classes_in_model} classes")

    # Warn if CSV and model disagree
    if num_classes_in_model != len(CLASS_NAMES):
        print(f"WARNING: Model has {num_classes_in_model} classes but dataset.csv has {len(CLASS_NAMES)}.")
        print(f"Using model's class count. Retrain if your dataset has changed.")
        # Trim CLASS_NAMES to match the model
        CLASS_NAMES = CLASS_NAMES[:num_classes_in_model]
else:
    print(f"WARNING: Model not found at {MODEL_PATH}. Run train_model.py first.")
    model = None

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ── Shared helpers ──────────────────────────────────────────────────
def predict_from_image(img: Image.Image):
    """Run model inference on a PIL Image. Returns (class_name, confidence)."""
    img = img.convert("RGB")
    tensor = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        probs = F.softmax(outputs, dim=1)
        confidence, idx = torch.max(probs, 1)
    return CLASS_NAMES[idx.item()], confidence.item()

def check_allergens(dish_name: str, user_allergies: list[str]):
    """Look up allergens for a dish from CSV data and match against user's list."""
    entry = DISH_DATA.get(dish_name)
    if not entry:
        return None, None  # dish not found
    ingredients = entry["ingredients"]
    declared_allergens = entry["allergens"]
    candidates = set(ingredients) | set(declared_allergens)
    allergens_found = [a for a in user_allergies if a in candidates]
    return ingredients, allergens_found

# ── Routes ──────────────────────────────────────────────────────────
@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.post("/check-food")
async def check_food(
    allergies: str = Form(...),
    user_confirm: str = Form(None),
    file: UploadFile = File(...)
):
    try:
        contents = await file.read()
        img = Image.open(io.BytesIO(contents))
        predicted_class, confidence = predict_from_image(img)

        # Use user correction if provided, otherwise use model prediction
        dish_name = user_confirm.strip().lower() if user_confirm and user_confirm.strip() else predicted_class

        user_allergies = [a.strip().lower() for a in allergies.split(",") if a.strip()]
        ingredients, allergens_found = check_allergens(dish_name, user_allergies)

        if ingredients is None:
            return {"error": f"Dish '{dish_name}' not found in dataset.csv. Check spelling or add it."}

        return {
            "predicted_dish": predicted_class,
            "confidence": round(confidence * 100, 2),
            "final_dish": dish_name,
            "user_allergies": user_allergies,
            "ingredients": ingredients,
            "allergens_found": allergens_found,
            "status": "SAFE" if not allergens_found else "NOT SAFE"
        }
    except Exception as e:
        traceback.print_exc()
        return {"error": "Internal server error", "details": str(e)}


@app.get("/live-cam")
async def enable_camera():
    """Opens OpenCV window on the server (desktop only)."""
    try:
        captured_path = live_cam()

        if not captured_path:
            return {"error": "No image captured"}

        img = Image.open(captured_path)
        predicted_class, confidence = predict_from_image(img)

        return {
            "predicted_dish": predicted_class,
            "confidence": round(confidence * 100, 2)
        }
    except Exception as e:
        traceback.print_exc()
        return {"error": "Live cam failed", "details": str(e)}


class CamAllergyCheck(BaseModel):
    allergies: str
    user_confirm: str = None

@app.post("/check-food-cam")
async def check_food_cam(body: CamAllergyCheck):
    """Allergen check using the image saved by OpenCV (desktop live cam flow)."""
    try:
        captured_path = "captured_food.jpg"
        if not os.path.exists(captured_path):
            return {"error": "No live cam image found. Capture an image first."}

        img = Image.open(captured_path)
        predicted_class, confidence = predict_from_image(img)

        dish_name = body.user_confirm.strip().lower() if body.user_confirm and body.user_confirm.strip() else predicted_class

        if dish_name not in DISH_DATA:
            return {"error": f"Dish '{dish_name}' not found in dataset.csv. Check spelling or add it."}

        user_allergies = [a.strip().lower() for a in body.allergies.split(",") if a.strip()]
        ingredients, allergens_found = check_allergens(dish_name, user_allergies)

        return {
            "predicted_dish": predicted_class,
            "confidence": round(confidence * 100, 2),
            "final_dish": dish_name,
            "user_allergies": user_allergies,
            "ingredients": ingredients,
            "allergens_found": allergens_found,
            "status": "SAFE" if not allergens_found else "NOT SAFE"
        }
    except Exception as e:
        traceback.print_exc()
        return {"error": "Internal server error", "details": str(e)}