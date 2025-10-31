from ultralytics import YOLO

model = YOLO('yolov8n.pt')

results = model.train(
    data='arrow_data.yaml', 
    epochs=300,             
    imgsz=640,              
    batch=16,               
    name='arrow_detection'  
)