from fastapi import FastAPI, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from tensorflow.keras.models import load_model
from PIL import Image
import numpy as np
import io
import psycopg2
import os
import traceback
from dotenv import load_dotenv
from camera import live_cam
from fastapi import FastAPI, Request
from fastapi.templating import Jinja2Templates
# FIX: Import directly from starlette to bypass the ImportError
from starlette.staticfiles import StaticFiles

# Optional: Hides those TensorFlow oneDNN warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

app = FastAPI()
load_dotenv()

# Ensure these folders exist in your project directory!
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

@app.get("/live-cam")
async def enable_camera():
    # This calls the function in your camera.py
    status = live_cam() 
    return {"status": status}

# Load CNN model--- i2 ung nakita m sa google
MODEL_PATH = "models/food_model.h5"
model = load_model(MODEL_PATH)
class_names = ["katsu curry", "shrimp sashimi", "takoyaki"]

# Connect to Neon DB --- i2 ung gamit q na postgre database, if u guys have an acc pwede q kau i-add. otherwise, 
#u can also mess w the databse sa windows powershell. i will send the connection string latur
DATABASE_URL = os.getenv("DATABASE_URL")  
conn = psycopg2.connect(DATABASE_URL)
cursor = conn.cursor()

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

        # keme palang to nde pa working ung blank na un....
        dish_name = user_confirm.lower().replace(" ", "_") if user_confirm else predicted_class

        # Query ingredients from DB
        cursor.execute("""
            SELECT ingredient_name
            FROM dish_ingredients di
            JOIN ingredients i ON di.ingredient_id = i.id
            JOIN dishes d ON di.dish_id = d.id
            WHERE d.dish_name = %s
        """, (dish_name,))
        ingredients = [row[0].lower() for row in cursor.fetchall()]

        # Check against user allergies
        user_allergies = [a.strip().lower() for a in allergies.split(",")]
        allergens_found = [ing for ing in ingredients if ing in user_allergies]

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