from ultralytics import YOLO

model = YOLO("runs/detect/arrow_detection5/weights/best.pt")
model.export(format="onnx", opset=12, simplify=True, dynamic=False, imgsz=640)