from fastapi import FastAPI, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import io
import csv
import os
import traceback
from dotenv import load_dotenv
from camera import live_cam

load_dotenv()

app = FastAPI()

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


from fastapi.staticfiles import StaticFiles

app.mount("/style", StaticFiles(directory="style"), name="style")


@app.get("/live-cam")
async def enable_camera():
    # This calls the function in your camera.py
    status = live_cam() 
    return {"status": status}

# Load CNN model
MODEL_PATH = "models/food_model.h5"
model = load_model(MODEL_PATH)
class_names = ["tiramisu", "vanilla cupcakes"]

# Load dish data from CSV (dataset.csv) and use it instead of a PostgreSQL database
DATASET_PATH = "dataset.csv"

def load_dish_data(path=DATASET_PATH):
    dishes = {}
    with open(path, newline="", encoding="utf-8") as csvfile:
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

DISH_DATA = load_dish_data()  # map lower(food product) -> data

@app.get("/", response_class=HTMLResponse)
async def read_root():
    with open("templates/index.html", "r") as f:
        return f.read()

# Predict dish from image
def predict_dish(image_file):
    contents = image_file.file.read()
    img = Image.open(io.BytesIO(contents)).resize((224, 224))
    img_array = np.array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)
    predictions = model.predict(img_array)
    predicted_class = class_names[np.argmax(predictions)]
    confidence = float(np.max(predictions))
    return predicted_class, confidence

@app.post("/check-food")
async def check_food(
    allergies: str = Form(...),
    user_confirm: str = Form(None),
    file: UploadFile = None
):
    try:
        if file is None:
            return {"error": "No image uploaded"}

        predicted_class, confidence = predict_dish(file)

        # Use user-confirmed dish name if provided, otherwise predicted class
        dish_name = user_confirm.strip().lower() if user_confirm else predicted_class.strip().lower()

        # Query ingredients and allergens from CSV data
        dish_name_key = dish_name.strip().lower()
        dish_entry = DISH_DATA.get(dish_name_key)

        if not dish_entry:
            return {
                "error": f"Dish '{dish_name}' not found in dataset. Add it to dataset.csv or correct the dish name." 
            }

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
