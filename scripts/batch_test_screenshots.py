import os
from pathlib import Path

import cv2
from ultralytics import YOLO

IMG_DIR = Path('/home/fan/Pictures/Screenshots')
OUT_DIR = Path('output_screenshots')
OUT_DIR.mkdir(exist_ok=True)
MODEL_PATH = 'runs/detect/arrow_detection5/weights/best.pt'
CLASS_NAMES = ['left_arrow', 'right_arrow']
COLORS = [(0, 255, 0), (0, 0, 255)]

model = YOLO(MODEL_PATH)

img_files = list(IMG_DIR.glob('*.png')) + list(IMG_DIR.glob('*.jpg')) + list(IMG_DIR.glob('*.jpeg'))
if not img_files:
    print('No images found in', IMG_DIR)
    exit(1)

for img_path in img_files:
    img = cv2.imread(str(img_path))
    if img is None:
        print(f'无法读取图片: {img_path}')
        continue
    results = model(img)[0]
    for box in results.boxes:
        cls = int(box.cls[0])
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        color = COLORS[cls % len(COLORS)]
        label = f'{CLASS_NAMES[cls]} {conf:.2f}'
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        cv2.putText(img, label, (x1, y1-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    out_path = OUT_DIR / img_path.name
    cv2.imwrite(str(out_path), img)
    print(f'Saved: {out_path}')
