import random
from pathlib import Path

import cv2

IMG_DIR = Path('datasets/arrow/images/train')
LBL_DIR = Path('datasets/arrow/labels/train')

# 类别名和颜色
CLASS_NAMES = ['left_arrow', 'right_arrow']
COLORS = [(0, 255, 0), (0, 0, 255)]  # 绿色/红色

# 随机选几张图片
img_files = sorted(list(IMG_DIR.glob('*.jpg')) + list(IMG_DIR.glob('*.png')))
if len(img_files) == 0:
    print('No images found!')
    exit(1)

sample_imgs = random.sample(img_files, min(5, len(img_files)))

for img_path in sample_imgs:
    lbl_path = LBL_DIR / (img_path.stem + '.txt')
    img = cv2.imread(str(img_path))
    h, w = img.shape[:2]
    if not lbl_path.exists():
        print(f'No label for {img_path.name}')
        continue
    with open(lbl_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls, cx, cy, bw, bh = parts
            cls = int(cls)
            cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
            # 反归一化
            x1 = int((cx - bw/2) * w)
            y1 = int((cy - bh/2) * h)
            x2 = int((cx + bw/2) * w)
            y2 = int((cy + bh/2) * h)
            color = COLORS[cls % len(COLORS)]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, CLASS_NAMES[cls], (x1, y1-5), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    cv2.imshow('arrow sample', img)
    cv2.waitKey(0)
cv2.destroyAllWindows()
