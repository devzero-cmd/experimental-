import os
import cv2
import json
import pandas as pd
from datetime import datetime
from ultralytics import YOLO
import sqlite3
from flask import Flask, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import shutil
from apscheduler.schedulers.background import BackgroundScheduler

DEVICE_LIST = ["IOT_0001", "IOT_0002"]
BASE_DIR = os.getcwd()

RAW_DIR = os.path.join(BASE_DIR, "images", "raw")
PROCESSED_DIR = os.path.join(BASE_DIR, "images", "processed")
MODEL_OUTPUT_DIR = os.path.join(BASE_DIR, "images", "model_output")
DB_DIR = os.path.join(BASE_DIR, "database")
JSON_DIR = os.path.join(DB_DIR, "json_logs")
EXCEL_DIR = os.path.join(DB_DIR, "excel")
MODEL_PATH = os.path.join(BASE_DIR, "model", "best.pt")
EXCEL_PATH = os.path.join(EXCEL_DIR, "egg_summary.xlsx")
DB_PATH = os.path.join(DB_DIR, "queue.db")

CONF_THRESHOLD = 0.1
BATCH_SIZE = 5

# Configure your processing time here (24-hour format)
PROCESS_HOUR = 17  # 5 PM

for folder in [RAW_DIR, PROCESSED_DIR, MODEL_OUTPUT_DIR, JSON_DIR, EXCEL_DIR]:
    os.makedirs(folder, exist_ok=True)

model = YOLO(MODEL_PATH)

conn = sqlite3.connect(DB_PATH, check_same_thread=False)
cursor = conn.cursor()
cursor.execute(
    """
CREATE TABLE IF NOT EXISTS queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    device_id TEXT,
    image_path TEXT UNIQUE,
    processed INTEGER DEFAULT 0
)
"""
)
conn.commit()

def save_json_result(data, filename):
    json_path = os.path.join(JSON_DIR, filename)
    with open(json_path, "w") as f:
        json.dump(data, f, indent=4)
    return json_path


def black_white_focus(image_path):
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    _, bw = cv2.threshold(img, 127, 255, cv2.THRESH_BINARY_INV)
    processed_path = os.path.join(PROCESSED_DIR, os.path.basename(image_path))
    cv2.imwrite(processed_path, bw)
    return processed_path


def draw_boxes(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return 0, ""
    results = model(image_path)[0]
    egg_count = 0
    for box in results.boxes:
        conf_val = float(box.conf[0])
        if conf_val < CONF_THRESHOLD:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls = int(box.cls[0])
        label_text = f"{model.names[cls]} ({conf_val*100:.1f}%)"
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(
            img,
            label_text,
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
        )
        egg_count += 1
    annotated_path = os.path.join(
        MODEL_OUTPUT_DIR,
        os.path.basename(image_path).rsplit(".", 1)[0] + "_annotated.jpg",
    )
    cv2.imwrite(annotated_path, img)
    return egg_count, annotated_path


def detect_eggs(image_path):
    return draw_boxes(image_path)


def enqueue_images(device_id, image_list):
    for img_path in image_list:
        raw_path = os.path.join(RAW_DIR, os.path.basename(img_path))
        shutil.copy(img_path, raw_path)
        try:
            cursor.execute(
                "INSERT INTO queue (device_id, image_path) VALUES (?, ?)",
                (device_id, raw_path),
            )
        except sqlite3.IntegrityError:
            pass
    conn.commit()


def update_excel(device_id, egg_count, timestamp):
    if os.path.exists(EXCEL_PATH):
        df_existing = pd.read_excel(EXCEL_PATH)
    else:
        df_existing = pd.DataFrame(columns=["Device ID", "Egg_Count", "DATE/TIME"])
    df_new = pd.DataFrame(
        [{"Device ID": device_id, "Egg_Count": egg_count, "DATE/TIME": timestamp}]
    )
    df_final = pd.concat([df_existing, df_new], ignore_index=True)
    df_final.to_excel(EXCEL_PATH, index=False)


def process_queue(batch_size=BATCH_SIZE):
    cursor.execute(
        "SELECT id, device_id, image_path FROM queue WHERE processed=0 ORDER BY id LIMIT ?",
        (batch_size,),
    )
    rows = cursor.fetchall()
    if not rows:
        print("[INFO] No pending images to process.")
        return
    print(f"[INFO] Processing {len(rows)} images...")
    for row in rows:
        queue_id, device_id, img_path = row
        bw_path = black_white_focus(img_path)
        egg_count, annotated_path = detect_eggs(img_path)
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        json_filename = os.path.splitext(os.path.basename(img_path))[0] + "_result.json"
        save_json_result(
            {
                "timestamp": timestamp,
                "device_id": device_id,
                "egg_count": egg_count,
                "raw_image": img_path,
                "processed_image": bw_path,
                "model_output_image": annotated_path,
            },
            json_filename,
        )
        cursor.execute("UPDATE queue SET processed=1 WHERE id=?", (queue_id,))
        conn.commit()
        update_excel(device_id, egg_count, timestamp)
    print("[INFO] Batch processing complete.")

app = Flask(__name__)

@app.route("/upload", methods=["POST"])
def upload_image():
    device_id = request.form.get("device_id", "UNKNOWN")
    file = request.files.get("image")
    if not file or not file.filename:
        return jsonify({"error": "No image provided"}), 400
    filename = secure_filename(file.filename or "unnamed.jpg")
    raw_path = os.path.join(RAW_DIR, filename)
    file.save(raw_path)
    enqueue_images(device_id, [raw_path])
    return jsonify({"status": "enqueued", "device_id": device_id, "image": filename})


@app.route("/files/<path:filename>")
def serve_file(filename):
    for folder in [RAW_DIR, PROCESSED_DIR, MODEL_OUTPUT_DIR, JSON_DIR]:
        full_path = os.path.join(folder, filename)
        if os.path.exists(full_path):
            return send_from_directory(folder, filename)
    return jsonify({"error": "File not found"}), 404


scheduler = BackgroundScheduler()
# Schedule process_queue() every day at PROCESS_HOUR
scheduler.add_job(
    lambda: process_queue(batch_size=BATCH_SIZE), "cron", hour=PROCESS_HOUR
)
scheduler.start()

if __name__ == "__main__":
    print(f"Server running. Images will be processed daily at {PROCESS_HOUR}:00")
    app.run(host="0.0.0.0", port=5000)


#------------------- Developed by: XDev' Shadows from the abyss ------------------------# 

# Missing - Bucket upload
# This code is not yet fully tested and need a little bit of model tuning
# For more documentation please ask. Thank you.