import os
import cv2
from ultralytics import YOLO
import tkinter as tk
from tkinter.filedialog import askopenfilenames
import shutil

MODEL_PATH = "model/best.pt"  
RAW_DIR = "images/raw"  
OUTPUT_DIR = "images/test_output" 
CONF_THRESHOLD = 0.1
for folder in [RAW_DIR, OUTPUT_DIR]:
    os.makedirs(folder, exist_ok=True)

root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)
img_files = askopenfilenames(title="Select image(s) to test YOLO")
root.destroy()

if not img_files:
    print("No files selected. Exiting.")
    exit()

copied_files = []
for f in img_files:
    dest_path = os.path.join(RAW_DIR, os.path.basename(f))
    shutil.copy(f, dest_path)
    copied_files.append(dest_path)

model = YOLO(MODEL_PATH)

for img_path in copied_files:
    print(f"Processing: {img_path}")
    img_name = os.path.basename(img_path)

    results = model(img_path)[0]
    print("Number of boxes detected:", len(results.boxes))
    for i, box in enumerate(results.boxes):
        print(
            f"Box {i}: cls={int(box.cls[0])}, conf={float(box.conf[0])}, coords={box.xyxy[0]}"
        )

    img = cv2.imread(img_path)
    if img is None:
        print(f"Failed to read image: {img_path}")
        continue

    egg_count = 0

    for i, box in enumerate(results.boxes):
        conf = float(box.conf[0])
        if conf < CONF_THRESHOLD:
            continue
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls = int(box.cls[0])
        label = f"{model.names[cls]} ({conf*100:.1f}%)"
        color = (0, 255, 255) 
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        egg_count += 1

    print(f"Total eggs detected (after threshold): {egg_count}")
    output_path = os.path.join(OUTPUT_DIR, f"{img_name.rsplit('.',1)[0]}_annotated.jpg")
    cv2.imwrite(output_path, img)
    print(f"Annotated image saved at: {output_path}\n")

print("All selected images processed!")
