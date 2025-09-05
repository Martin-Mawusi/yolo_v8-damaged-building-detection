import cv2
import os
import cvzone
from ultralytics import YOLO

# Load your trained YOLO model
model = YOLO("DamadeBuildingDetection_model/best.pt")

cap = cv2.VideoCapture("IMAGES/VIDEO2.mp4")

# video properties
fps = int(cap.get(cv2.CAP_PROP_FPS))
width = 1080
height = 720

# output folder
output_folder = "output_videos"
os.makedirs(output_folder, exist_ok=True)

# Define video writer
output_path = os.path.join(output_folder, "processed_video_1.mp4")

# Try XVID codec first (usually works better)
fourcc = cv2.VideoWriter_fourcc(*'XVID')
out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

# If XVID doesn't work, you can try these alternatives:
# fourcc = cv2.VideoWriter_fourcc(*'MP4V')  # Original codec you used
# fourcc = cv2.VideoWriter_fourcc(*'H264')  # H.264 codec (if available)

frame_count = 0
while True:
    success, frame = cap.read()
    if not success:
        break

    # Resize frame
    resized_frame = cv2.resize(frame, (width, height))

    # Run YOLO prediction on this frame
    results = model(resized_frame, conf=0.8, verbose=False)

    for r in results:
        boxes = r.boxes

        if boxes is not None:  # if any detections exist
            centers = []  # initialize centers list for each frame

            for i, box in enumerate(boxes, start=1):
                # Bounding box
                x1, y1, x2, y2 = map(int, box.xyxy[0])

                # Calculate center
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                centers.append((cx, cy))

                # Draw rectangle
                cv2.rectangle(resized_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                # Confidence & Class
                conf = float(box.conf[0])
                cls = int(box.cls[0])
                label = f"{r.names[cls]} {conf:.2f}"

                # Draw red dot at center
                cv2.circle(resized_frame, (cx, cy), 4, (0, 0, 255), -1)

                # Label with coordinates
                cv2.putText(resized_frame, f"({cx},{cy})", (cx - 45, cy + 25),
                            cv2.FONT_HERSHEY_COMPLEX, 0.6, (255, 255, 255), 1)

                # Corner rectangle (using xywh format)
                x, y, w, h = box.xywh[0]
                x1_corner = int(x - w / 2)
                y1_corner = int(y - h / 2)
                bbox = (x1_corner, y1_corner, int(w), int(h))

                cvzone.cornerRect(resized_frame, bbox, l=3, rt=1, colorC=(255, 0, 0), colorR=(0, 255, 0))

                # Put text above box
                cvzone.putTextRect(resized_frame, label, (x1, y1 - 10), scale=1.5, thickness=2,
                                   colorR=(255, 0, 0), offset=2, border=1)

    # Write the processed frame to the output video
    out.write(resized_frame)

    # Show result (optional - you can comment this out for faster processing)
    cv2.imshow("YOLO Detection", resized_frame)

    frame_count += 1
    if frame_count % 30 == 0:  # Print progress every 30 frames
        print(f"Processed {frame_count} frames...")

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release everything properly
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"Video processing completed! Output saved to: {output_path}")
print(f"Total frames processed: {frame_count}")