# main.py
from model import YoloModel
from detector import Detector
from draw_utils import draw_detections
import cv2



def main():
    # 1. Load YOLO model
    yolo_model = YoloModel("yolov8n.pt")
    model = yolo_model.get_model()

    # 2. Initialize detector
    detector = Detector(model)

    # 3. Start webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: Cannot open webcam")
        return

    # 4. Real-time loop
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            break

        # 5. Run detection
        detections = detector.detect_objects(frame)

        # 6. Draw results on frame
        frame = draw_detections(frame, detections)

        # 7. Display frame
        cv2.imshow("Real-Time Object Detection", frame)

        # 8. Exit on 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 9. Release resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
