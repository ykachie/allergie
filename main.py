from fastapi import FastAPI, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
import torch
from torchvision import models, transforms
from PIL import Image
import io
import csv
import os
import traceback
from dotenv import load_dotenv
from camera import live_cam
from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
from starlette.staticfiles import StaticFiles

# Optional: Hides those TensorFlow oneDNN warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

app = FastAPI()
load_dotenv()

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    # This renders templates/index.html
    return templates.TemplateResponse(request=request, name="index.html")


# Enable CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

from fastapi.staticfiles import StaticFiles

app.mount("/style", StaticFiles(directory="style"), name="style")



@app.get("/live-cam")
async def enable_camera():
    # This calls the function in your camera.py
    status = live_cam() 
    return {"status": status}

# Load class names and PyTorch model
class_names = ["almond cookies", "banana smoothie", "berry parfait", "berry smoothie", "blueberry pancakes", "chocolate cake",
               "chocolate chip cookies", "chocolate chip pancakes", "chocolate mousse", "cinnamon rolls", "raspberry cheesecake",
               "s'mores", "strawberry shortcake", "tiramisu", "vanilla cupcakes", "vanilla ice cream"]

import asyncio
from concurrent.futures import ThreadPoolExecutor

executor = ThreadPoolExecutor()

# global placeholders
model = None
DISH_DATA = None

MODEL_PATH = "models/food_model.pth"
DATASET_PATH = "dataset.csv"

async def load_model_async():
    global model
    loop = asyncio.get_running_loop()
    def load_model():
        m = models.resnet18()
        num_ftrs = m.fc.in_features
        m.fc = torch.nn.Linear(num_ftrs, len(class_names))
        m.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
        m.eval()
        return m
    model = await loop.run_in_executor(executor, load_model)
    print("Model loaded")

async def load_data_async():
    global DISH_DATA
    loop = asyncio.get_running_loop()
    def load_csv():
        dishes = {}
        with open(DATASET_PATH, newline="", encoding="utf-8") as csvfile:
            reader = csv.DictReader(csvfile)
            for row in reader:
                name = row.get("Food Product", "").strip().lower()
                if not name:
                    continue

                ingredients = []
                for field in ["Main Ingredient", "Sweetener", "Fat/Oil", "Seasoning"]:
                    value = row.get(field, "").strip()
                    if not value or value.lower() == "none":
                        continue
                    for item in value.split(","):
                        item = item.strip()
                        if item and item.lower() != "none":
                            ingredients.append(item.lower())

                allergens = []
                allergen_field = row.get("Allergens", "")
                if allergen_field:
                    for item in allergen_field.split(","):
                        item = item.strip()
                        if item:
                            allergens.append(item.lower())

                dishes[name] = {
                    "ingredients": sorted(set(ingredients)),
                    "allergens": sorted(set(allergens))
                }
        return dishes
    DISH_DATA = await loop.run_in_executor(executor, load_csv)
    print("Dish data loaded")

@app.on_event("startup")
async def startup_event():
    await asyncio.gather(load_model_async(), load_data_async())


@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("templates/index.html", "r") as f:
        return f.read()

# Predict dish from image
def predict_dish(image_file, excluded_dishes=None):
    global model
    contents = image_file.file.read()
    img = Image.open(io.BytesIO(contents)).convert('RGB')
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    img_tensor = transform(img).unsqueeze(0)
    with torch.no_grad():
        outputs = model(img_tensor)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        if excluded_dishes:
            for excluded_name in excluded_dishes:
                excluded_name = excluded_name.strip().lower()
                for idx, name in enumerate(class_names):
                    if name.lower() == excluded_name:
                        probabilities[0, idx] = 0.0
                        break
        if torch.max(probabilities).item() == 0:
            return None, 0.0
        confidence, predicted_idx = torch.max(probabilities, 1)
    predicted_class = class_names[predicted_idx.item()]
    return predicted_class, confidence.item()

@app.post("/check-food")
async def check_food(
    allergies: str = Form(...),
    user_confirm: str = Form(None),
    excluded_dishes: str = Form(None),
    file: UploadFile = None
):
    try:
        if file is None:
            return {"error": "No image uploaded"}

        excluded_list = []
        if excluded_dishes:
            excluded_list = [item.strip() for item in excluded_dishes.split(",") if item.strip()]

        predicted_class, confidence = predict_dish(file, excluded_list)

        if predicted_class is None:
            return {
                
                "predicted_dish": None,
                "confidence": 0.0,
                "final_dish": "Not in database",
                "user_allergies": [],
                "ingredients": [],
                "allergens_found": [],
                "status": "NOT IN DATABASE"
            }

        # Use user-confirmed dish name if provided, otherwise predicted class
        dish_name = user_confirm.strip().lower() if user_confirm else predicted_class.strip().lower()

        # Query ingredients and allergens from CSV data
        dish_name_key = dish_name.strip().lower()
        dish_entry = DISH_DATA.get(dish_name_key)


        ingredients = dish_entry.get("ingredients", [])
        dish_allergens = dish_entry.get("allergens", [])

        # Check against user allergies (includes both ingredient match and declared allergens)
        user_allergies = [a.strip().lower() for a in allergies.split(",") if a.strip()]
        allergen_candidates = set(ingredients) | set(dish_allergens)
        allergens_found = [a for a in user_allergies if a in allergen_candidates]

        safe_status = "SAFE" if not allergens_found else "NOT SAFE"

        return {
            "predicted_dish": predicted_class,
            "confidence": round(confidence*100, 2),
            "final_dish": dish_name,
            "user_allergies": user_allergies,
            "ingredients": ingredients,
            "allergens_found": allergens_found,
            "status": safe_status
        }
    except Exception as e:
        traceback.print_exc()
        return {"error": "Internal server error", "details": str(e)}