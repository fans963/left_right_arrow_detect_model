import shutil
from pathlib import Path

data_set_root=Path('datasets/tt100k')
target_index_map = {'i12': 0, 'i10': 1}  # 0: left_arrow, 1: right_arrow

def process_data(dir):
    image_path=data_set_root/'images'/dir
    label_path=data_set_root/'labels'/dir
    output_image_path=Path('datasets/arrow/images')/dir
    output_label_path=Path('datasets/arrow/labels')/dir
    output_image_path.mkdir(parents=True,exist_ok=True)
    output_label_path.mkdir(parents=True,exist_ok=True)
    for label_file in label_path.glob('*.txt'):
        with open(label_file,'r') as f:
            lines=f.readlines()
        image_file=image_path/(label_file.stem+'.jpg')
        if not image_file.exists():
            continue
        output_label_file=output_label_path/(label_file.stem+'.txt')
        with open(output_label_file,'w') as f:
            for line in lines:
                parts=line.strip().split()
                if len(parts)<6:
                    continue
                idx=parts[0]
                if idx not in target_index_map:
                    continue
                try:
                    x1=float(parts[1])
                    y1=float(parts[2])
                    x2=float(parts[3])
                    y2=float(parts[4])
                    img_w=float(parts[5])
                    img_h=float(parts[6])
                except Exception:
                    continue
                cx=(x1+x2)/2/img_w
                cy=(y1+y2)/2/img_h
                w=abs(x2-x1)/img_w
                h=abs(y2-y1)/img_h
                cls=target_index_map[idx]
                f.write(f'{cls} {cx} {cy} {w} {h}\n')
        shutil.copy(image_file,output_image_path/image_file.name)
    