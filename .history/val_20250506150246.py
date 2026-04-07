from ultralytics import YOLO

if __name__ == '__main__':
    model = YOLO('runs/detect/train128/weights/best.pt') # 自己训练结束后的模型权重
    model.val(data='datasets/safe.yaml',
              split='test',
              imgsz=640,
              batch=2,
              conf=0.001,
              iou=0.4,#0.8742,
              show=True,
              save_json=True, # if you need to cal coco metrice
              project='runs/val',
              name='exp',
              )
