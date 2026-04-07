yolo task=detect mode=train model=yolov8-slimneck.yaml data=datasets/safe.yaml batch=-1 epochs=150 imgsz=640 workers=0 device=0 patience=50 close_mosaic=70 cos_lr=True



yolo detect train data=C:\Users\Administrator\Desktop\ultralytics-main\datasets\safe.yaml  model=C:\Users\Administrator\Desktop\ultralytics-main\ultralytics\cfg\models\v8\yolov8-CA.yaml batch=32 epochs=200 imgsz=640 workers=0 device=0 patience=50 close_mosaic=70 cos_lr=True lr0=0.001 
yolo detect train data=C:\Users\Administrator\Desktop\ultralytics-main\datasets\safe.yaml  model=C:\Users\Administrator\Desktop\ultralytics-main\ultralytics\cfg\models\v8\yolov8-EdgeAware.yaml batch=4 epochs=2 imgsz=640 workers=0 device=0 patience=50 close_mosaic=70 cos_lr=True lr0=0.001 



yolo detect predict  model=C:\Users\Administrator\Desktop\ultralytics-main\runs\detect\train23\weights\best.pt source=datasets/test.txt save=True conf=0.5 batch=16 epochs=200 imgsz=640 workers=0 device=0 patience=50 close_mosaic=10 cos_lr=True lr0=0.001 
