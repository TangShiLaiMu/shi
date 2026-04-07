from ultralytics import YOLO
 
if __name__=="__main__":
    
    pth_path=r"runs/detect/train13/weights/best.pt"
 
    test_path=r"C:\Users\Administrator\Desktop\ultralytics-main\datasets\test"
    # Load a model
    #model = YOLO('yolov8n.pt')  # load an official model
    model = YOLO(pth_path)  # load a custom model
 
    # Predict with the model
    results = model(test_path,save=True,conf=0.65)  # predict on an image