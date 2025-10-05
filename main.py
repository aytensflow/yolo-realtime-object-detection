"""
main.py
Simple realtime YOLOv8 demo (webcam).
Press 'q' to quit.
"""
import cv2
from ultralytics import YOLO

def main():
    # Load small YOLOv8 model (will auto-download if not present)
    model = YOLO("yolov8n.pt")  # yolov8n = fast & small

    cap = cv2.VideoCapture(0)  # 0 = default webcam
    if not cap.isOpened():
        print("ERROR: Cannot open webcam (0). Try changing the camera index or use a video file.")
        return

    print("Starting webcam. Press 'q' to quit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Run inference
        results = model(frame)
        annotated_frame = results[0].plot()

        cv2.imshow("YOLOv8 Realtime Demo", annotated_frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
