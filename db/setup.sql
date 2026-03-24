CREATE TABLE dishes (
    id SERIAL PRIMARY KEY,
    dish_name VARCHAR(100) UNIQUE
);

CREATE TABLE ingredients (
    id SERIAL PRIMARY KEY,
    ingredient_name VARCHAR(100)
);

CREATE TABLE dish_ingredients (
    dish_id INT REFERENCES dishes(id),
    ingredient_id INT REFERENCES ingredients(id)
);