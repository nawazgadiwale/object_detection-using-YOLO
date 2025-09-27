from model import YoloModel
import cv2

class Detector:
    def __init__(self,model):
        self.model = model

    def detect_objects(self,frame,conf_threshold = 0.3):

        results = self.model(frame)

        detections = []
        for r in results:
            for box in r.boxes:
                x1,y1,x2,y2 = map(int,box.xyxy[0])

                confidence = float(box.conf[0])
                if confidence < conf_threshold:
                    continue

                cls = int(box.cls[0])
                label = self.model.names[cls]

                detections.append({"label": label , "confidence": confidence , "box": [x1,y1,x2,y2]})

        return detections