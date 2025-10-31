import shutil
from pathlib import Path

# 配置路径
SRC_ROOT = Path('unprocessed_dataset')
DST_ROOT = Path('datasets/arrow')

# 数据集子目录
DATASETS = [
    {
        'img_dir': SRC_ROOT / 'dataset_1' / 'tsrd-train',
        'ann_file': SRC_ROOT / 'dataset_1' / 'TsignRecgTrain4170Annotation.txt',
        'split': 'train',
    },
    {
        'img_dir': SRC_ROOT / 'dataset_2' / 'TSRD-Test',
        'ann_file': SRC_ROOT / 'dataset_2' / 'TsignRecgTest1994Annotation.txt',
        # treat all data as training set per user request
        'split': 'train',
    },
]

# 索引到类别映射
target_index_map = {'22': 0, '24': 1}  # 0: left_arrow, 1: right_arrow

# 输出目录
for split in ['train']:
    (DST_ROOT / 'images' / split).mkdir(parents=True, exist_ok=True)
    (DST_ROOT / 'labels' / split).mkdir(parents=True, exist_ok=True)

def parse_annotation_line(line):
    # 新格式：图片名;x1;y1;w;h;x2;y2;类别;
    parts = line.strip().split(';')
    if len(parts) < 8:
        return None
    img_name = parts[0]
    idx = parts[-2].strip()  # 倒数第二列为类别，去除空白
    try:
        img_w = float(parts[1])
        img_h = float(parts[2])
        x1 = float(parts[3])
        y1 = float(parts[4])
        x2 = float(parts[5])
        y2 = float(parts[6])
    except Exception:
        return None
    bbox = [x1, y1, x2, y2]
    return img_name, idx, bbox, img_w, img_h

def convert_bbox_to_yolo(bbox, img_w, img_h):
    # bbox: [x1, y1, x2, y2]，像素坐标
    x1, y1, x2, y2 = bbox
    cx = (x1 + x2) / 2 / img_w
    cy = (y1 + y2) / 2 / img_h
    w = abs(x2 - x1) / img_w
    h = abs(y2 - y1) / img_h
    return cx, cy, w, h

def process_dataset(img_dir, ann_file, split, start_idx=0):
    img_map = {}
    skipped = 0
    total = 0
    # 统计所有目标图片
    with open(ann_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
    for line in lines:
        parsed = parse_annotation_line(line)
        if not parsed:
            skipped += 1
            continue
        img_name, idx, bbox, img_w, img_h = parsed
        if idx not in target_index_map:
            skipped += 1
            continue
        label = target_index_map[idx]
        img_path = img_dir / img_name
        if not img_path.exists():
            print(f"[WARN] 图片不存在: {img_path}")
            skipped += 1
            continue
        img_map.setdefault(img_name, []).append((label, bbox, img_w, img_h))
    # 复制图片和生成标签
    sorted_imgs = sorted(img_map.keys())
    for i, img_name in enumerate(sorted_imgs):
        img_path = img_dir / img_name
        new_name = f"{start_idx + i:05d}"
        ext = img_path.suffix.lower()
        dst_img = DST_ROOT / 'images' / split / (new_name + ext)
        dst_lbl = DST_ROOT / 'labels' / split / (new_name + '.txt')
        shutil.copy(img_path, dst_img)
        with open(dst_lbl, 'w') as f:
            for label, bbox, img_w, img_h in img_map[img_name]:
                yolo_box = convert_bbox_to_yolo(bbox, img_w, img_h)
                f.write(f"{label} {' '.join(f'{x:.6f}' for x in yolo_box)}\n")
        total += 1
    print(f"[INFO] 数据集 {img_dir} 处理完成: 共转换 {total} 张图片，跳过 {skipped} 条记录。")
    return start_idx + total

def main():
    idx = 0
    print("[INFO] 开始数据集转换...")
    for ds in DATASETS:
        idx = process_dataset(ds['img_dir'], ds['ann_file'], 'train', start_idx=idx)
    print(f"[INFO] 全部处理完成，总共转换 {idx} 张图片。输出目录: {DST_ROOT}/images/train, {DST_ROOT}/labels/train")

if __name__ == '__main__':
    main()
