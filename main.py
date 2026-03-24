from fastapi import FastAPI, UploadFile, File, Form, HTTPException
import psycopg2
from psycopg2.extras import RealDictCursor
import os

app = FastAPI()

# Reuse a single connection object; reconnect if needed.
conn = None
cursor = None


def get_database_url():
    url = os.getenv("DATABASE_URL")
    if not url:
        url = "postgresql://neondb_owner:npg_2lsNBORWJ6fw@ep-silent-leaf-amy2dtwe-pooler.c-5.us-east-1.aws.neon.tech/neondb?sslmode=require&channel_binding=require"
    return url


def connect_db():
    global conn, cursor
    dsn = get_database_url()
    if not dsn:
        raise RuntimeError("DATABASE_URL environment variable is not set")
    try:
        conn = psycopg2.connect(dsn, cursor_factory=RealDictCursor, sslmode="require")
        cursor = conn.cursor()
    except Exception as exc:
        raise RuntimeError(f"Failed to connect to database: {exc}") from exc


def ensure_db_connection():
    global conn, cursor
    if conn is None or conn.closed != 0:
        connect_db()


@app.on_event("startup")
async def startup_event():
    try:
        ensure_db_connection()
    except Exception as exc:
       
        print(f"Error connecting to DB on startup: {exc}")


def detect_dish(image: UploadFile):
   #how do we detect dis......
    return "shrimp fried rice"


# naka comment kasi di pa tau nakakatrain ng model to recognize the dish
def get_ingredients(dish_name: str):
    ensure_db_connection()
    query = """
    SELECT i.name, i.allergen_type
    FROM dishes d
    JOIN dish_ingredients di ON d.dish_id = di.dish_id
    JOIN ingredients i ON di.ingredient_id = i.ingredient_id
    WHERE lower(d.name) = lower(%s);
    """
    cursor.execute(query, (dish_name,))
    rows = cursor.fetchall()
    if not rows:
        raise LookupError(f"Dish not found in database: {dish_name}")
    return rows


@app.post("/check-food")
async def check_food(allergies: str = Form(...), image: UploadFile = File(...)):
    user_allergies = [a.strip().lower() for a in allergies.split(",") if a.strip()]
    if not user_allergies:
        raise HTTPException(status_code=400, detail="Please provide at least one allergy.")

    dish_name = detect_dish(image)

    try:
        ingredients = get_ingredients(dish_name)
    except LookupError as le:
        raise HTTPException(status_code=404, detail=str(le))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"DB query failed: {exc}")

    for row in ingredients:
        ing_name = row.get("name")
        allergen = row.get("allergen_type")
        if allergen and allergen.strip().lower() in user_allergies:
            return {
                "status": "NOT SAFE",
                "dish": dish_name,
                "reason": f"Contains {ing_name} ({allergen})"
            }

    return {
        "status": "SAFE",
        "dish": dish_name,
        "detected_allergies": user_allergies,
        "ingredients": ingredients
    }
