# --- Bukti Eksekusi ---

from datetime import datetime

print("NIM  :", "310125023897")
print("Waktu:", datetime.now().strftime("%d-%m-%Y %H-%M-%S")) # inti

# -----------------------------------------------------------


from ultralytics import YOLO
from pathlib import Path
import os
import re
import pandas as pd
from collections import Counter

SCRIPT_DIR = Path(__file__).resolve().parent

MODEL_DIR = SCRIPT_DIR.parent / "notebooks" / "model"
model = YOLO(f"{MODEL_DIR}/yolo11n.pt") #inti

path = SCRIPT_DIR / "foto"
dir_list = sorted(os.listdir(path), # inti
    key=lambda f: [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', f)]
)

def yolo_to_dict(res)->list: # inti
    daftar = []
    for box in res.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()   
        daftar.append({
            "label": res.names[int(box.cls[0])],   
            "confidence": round(float(box.conf[0]), 2),
            "x1" : int(x1),
            "y1" : int(y1),
            "x2" : int(x2),
            "y2" : int(y2)
        })
    return daftar

def result_to_df(res: list)->pd.DataFrame: # inti
    df = pd.DataFrame(res)
    return df

for i, img in enumerate(dir_list): # inti
    res = model(source=f"{path}/{img}", conf=0.2, verbose=False) # inti

    orig_h, orig_w = res[0].orig_shape # inti

    class_ids = res[0].boxes.cls.int().tolist()
    counts = Counter(class_ids)
    item_counts = {res[0].names[cls_id]: count for cls_id, count in counts.items()}
    summary = ", ".join(f"{count} {name}" for name, count in item_counts.items()) # inti

    speed = res[0].speed
    total_ms = sum(speed.values()) # inti

    for result in res:
        result.save(filename=f"./hasil/310125023897_bukti_{i+1}.jpg") # inti

    res_dict = yolo_to_dict(res[0]) # inti
    res_df = result_to_df(res_dict) # inti
    res_df.to_csv(f"./to-csv/deteksi_{i+1}.csv") # inti

    print(f"image {i+1}/{len(dir_list)} {img} : {orig_h}x{orig_w} {summary}, {total_ms:.2f}ms")
    print(f"Speed : {speed['preprocess']:.1f}ms preprocess, {speed["inference"]:.1f}ms inference, {speed['postprocess']:.1f}ms postprocess\n")

print(f"Results saved to hasil")
print(f"Saved to to-csv")