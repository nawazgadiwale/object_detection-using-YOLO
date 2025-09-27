import cv2


def draw_detections(frame,detections):
    """t draw bounding box and labels over frame based detections """
    for det in detections:
        label = det["label"]
        confidence = det["confidence"]
        x1,y1,x2,y2 = det["box"]
        #drwa rectangle
        cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
        # text with label and cofidence
        text = f"{label}:{confidence:.2f}"

        # Draw background for text
        (text_width, text_height), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, y1 - 25), (x1 + text_width, y1), (0, 255, 0), -1)

        # Draw the text itself
        cv2.putText(frame, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

    return frame