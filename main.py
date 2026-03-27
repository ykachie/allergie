import os
import io
import torch
import torch.nn as nn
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

if os.path.exists("style"):
    app.mount("/style", StaticFiles(directory="style"), name="style")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 1. STRICT DATASET & ALLERGENS (Milk and Dairy are separate)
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

NUM_CLASSES = len(dataset)
MODEL_PATH = "models/food_model.pth"
device = torch.device("cpu")

def get_model():
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, NUM_CLASSES)
    return m

model = get_model()
if os.path.exists(MODEL_PATH):
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

@app.post("/check-food")
async def check_food(allergies: str = Form(...), user_confirm: str = Form(None), file: UploadFile = File(...)):
    if user_confirm and user_confirm.strip():
        confirmed_dish = user_confirm.lower().strip()
        ingredients = ALLERGEN_MAP.get(confirmed_dish, [])
        user_list = [a.strip().lower() for a in allergies.split(",")]
        found = [ing for ing in ingredients if ing in user_list]
        return {
            "is_manual": True,
            "predictions": [{"dish": confirmed_dish, "status": "SAFE" if not found else "NOT SAFE", "allergens": found}]
        }

    await file.seek(0)
    img_bytes = await file.read()
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    tensor = preprocess(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = F.softmax(outputs[0], dim=0).numpy()

    all_results = []
    user_list = [a.strip().lower() for a in allergies.split(",")]

    for i in range(NUM_CLASSES):
        dish_name = dataset[i]
        ingredients = ALLERGEN_MAP.get(dish_name, [])
        found = [ing for ing in ingredients if ing in user_list]
        all_results.append({
            "dish": dish_name,
            "confidence": round(float(probs[i]) * 100, 2),
            "status": "SAFE" if not found else "NOT SAFE",
            "allergens": found
        })

    all_results.sort(key=lambda x: x['confidence'], reverse=True)
    return {"is_manual": False, "predictions": all_results}

@app.get("/", response_class=HTMLResponse)
async def home():
    with open("templates/index.html", "r", encoding="utf-8") as f:
        return f.read()