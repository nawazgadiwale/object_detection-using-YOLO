from ultralytics import YOLO

class YoloModel:
    def __init__(self,model_name="yolov9n.pt"):
        self.model = YOLO(model_name)

    def get_model(self):
        return self.model