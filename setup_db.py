import psycopg2
import os

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    print("DATABASE_URL not set")
    exit(1)

conn = psycopg2.connect(DATABASE_URL)
cursor = conn.cursor()

with open("db/setup.sql", "r") as f:
    sql = f.read()

cursor.execute(sql)
conn.commit()

print("Database setup complete")

cursor.close()
conn.close()