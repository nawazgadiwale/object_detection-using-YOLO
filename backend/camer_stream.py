from model import YoloModel
from detector import Detector
import cv2

def get_camera_frames():
    # 1. Load YOLO model
    model = YoloModel("yolov8n.pt")
    detector = Detector(model)

    # 2. Start webcam
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Error: Could not open webcam")
        return

    # 3. Read frames in real-time
    while True:
        ret, frame = cap.read()
        if not ret:
            print("❌ Failed to grab frame")
            break

        # 4. Run detection
        detections = detector.detect_objects(frame)

        # 5. Draw bounding boxes
        for d in detections:
            x1, y1, x2, y2 = d["box"]
            label = f"{d['label']} {d['confidence']:.2f}"
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # 6. Show the frame
        cv2.imshow("Real-Time Object Detection", frame)

        # 7. Break when 'q' is pressed
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # 8. Clean up
    cap.release()
    cv2.destroyAllWindows()

# Run it directly
if __name__ == "__main__":
    get_camera_frames()
