import ultralytics
# print("Ultralytics version:", ultralytics.__version__)
import cvzone
from ultralytics import YOLO
import cv2

frame = cv2.imread('IMAGES/Blantyre2.JPG')
imgR = cv2.resize(frame, (1080, 720))
# img1=cv2.imread('test images/three.jpeg')
# cv2.imshow("Resized Image", imgR)
cv2.waitKey(3000)


# Load your trained model
model = YOLO('DamadeBuildingDetection_model/best.pt')

# Run prediction on an image
results = model.predict(imgR, save=True, conf=0.6)

# Loop through results if you want to visualize
# for r in results:
#     img = r.plot()  # Draw predictions on the image

for r in results:
    img = r.orig_img.copy()  # get the original image
    boxes = r.boxes

    centers = []  # put this before the loop over boxes

    # for box in boxes:
    #     x1, y1, x2, y2 = map(int, box.xyxy[0])  # bounding box corners
    #     cx, cy = (x1 + x2) // 2, (y1 + y2) // 2  # center point
    #     centers.append((cx, cy))  # save in list
    #
    #     # draw a small red dot at the center
    #     cv2.circle(img, (cx, cy), 4, (0, 0, 255), -4)

    for i, box in enumerate(boxes, start=1):
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
        centers.append((cx, cy))

        # draw red dot
        cv2.circle(img, (cx, cy), 4, (0, 0, 255), -1)

        # label with ID number
        cv2.putText(img,  f"({cx},{cy})", (cx -45, cy + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (9, 10, 11), 2)

    for box in boxes:
        # xywh gives center-x, center-y, width, height
        x, y, w, h = box.xywh[0]

        # Convert to top-left x,y for cvzone.cornerRect
        x1 = int(x - w/2)
        y1 = int(y - h/2)
        bbox = (x1, y1, int(w), int(h))

        cvzone.cornerRect(img, bbox, l=3, rt=1, colorC=(255, 0, 0), colorR=(0, 255, 0))

        # Get confidence and class
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        label = f"{r.names[cls]} {conf:.2f}"

        # Put text above box
        cvzone.putTextRect(img, label, (x1, y1 - 10), scale=1.5, thickness=2, colorR=(255, 0, 0), offset=2, border=1)
        # cvzone.putTextRect(
        #     img,
        #     label,
        #     (x1, y1 - 10),
        #     scale=1.7,  # smaller text size
        #     thickness=1,  # thinner text
        #     colorR=(255, 0, 0),  # rectangle color
        #     colorT=(255, 255, 255),  # text color (white)
        #     offset=5,  # reduce padding around text
        #     border=1  # thin border for sharpness
        # )
    cv2.imwrite("output_videos/Frame_1.jpg", img)

    cv2.imshow("Result", img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

