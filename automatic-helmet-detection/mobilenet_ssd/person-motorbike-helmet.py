from imutils.video import FPS  # type: ignore
import numpy as np
import imutils  # type: ignore
import time
import cv2
from keras.models import load_model  # type: ignore

# Class labels MobileNet SSD was trained on
CLASSES = ['background', 'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus',
           'car', 'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse',
           'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']

COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))

# Load object detection model
print("[INFO] Loading detection model...")
net = cv2.dnn.readNetFromCaffe('MobileNetSSD_deploy.prototxt.txt', 'MobileNetSSD_deploy.caffemodel')

# Load helmet classification model
print("[INFO] Loading helmet classification model...")
try:
    loaded_model = load_model('new_helmet_model.h5')
except Exception as e:
    print("[ERROR] Failed to load helmet model:", e)
    exit(1)

# Start video stream
print("[INFO] Starting video stream...")
cap = cv2.VideoCapture('vid1.mp4')
fps = FPS().start()

# Optional: Save output video
fourcc = cv2.VideoWriter_fourcc(*'XVID')
ret, sample_frame = cap.read()
if not ret:
    print("[ERROR] Failed to read video file.")
    exit(1)
height, width = sample_frame.shape[:2]
out = cv2.VideoWriter('output.avi', fourcc, 20.0, (width, height))
cap.set(cv2.CAP_PROP_POS_FRAMES, 0)  # Reset video after sampling frame

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = imutils.resize(frame, width=600)
    (h, w) = frame.shape[:2]

    # Prepare image for object detection
    blob = cv2.dnn.blobFromImage(cv2.resize(frame, (300, 300)),
                                 0.007843, (300, 300), 127.5)
    net.setInput(blob)
    detections = net.forward()

    persons = []
    motorbi = []

    # Detect persons and motorbikes
    for i in np.arange(0, detections.shape[2]):
        confidence = detections[0, 0, i, 2]
        if confidence > 0.5:
            idx = int(detections[0, 0, i, 1])
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            (startX, startY, endX, endY) = box.astype("int")

            if idx == 15:  # person
                persons.append((startX, startY, endX, endY))
            elif idx == 14:  # motorbike
                motorbi.append((startX, startY, endX, endY))

    # Match each motorbike to its nearest person
    for bike_box in motorbi:
        min_distance = float('inf')
        matched_person = None

        for person_box in persons:
            dist = sum(abs(b - p) for b, p in zip(bike_box, person_box))
            if dist < min_distance:
                min_distance = dist
                matched_person = person_box

        if matched_person:
            # Draw bounding boxes
            cv2.rectangle(frame, (bike_box[0], bike_box[1]), (bike_box[2], bike_box[3]), COLORS[14], 2)
            cv2.rectangle(frame, (matched_person[0], matched_person[1]),
                          (matched_person[2], matched_person[3]), COLORS[15], 2)

            # Extract head ROI
            top = max(0, matched_person[1])
            bottom = min(h, top + (matched_person[3] - matched_person[1]) // 4)
            left = max(0, matched_person[0])
            right = min(w, matched_person[2])
            roi = frame[top:bottom, left:right]

            if roi.size > 0:
                try:
                    img_array = cv2.resize(roi, (50, 50))
                    gray_img = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
                    img = gray_img.reshape(1, 50, 50, 1) / 255.0
                    prediction = loaded_model.predict(img, verbose=0)
                    prob = round(float(prediction[0][0]), 2)

                    label = f"Helmet: {prob}"
                    y_text = top - 10 if top - 10 > 10 else top + 15
                    cv2.putText(frame, label, (left, y_text),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[0], 2)
                except Exception as e:
                    print("[WARN] Failed to predict helmet:", e)

    # Show and save frame
    cv2.imshow('Helmet Detection', frame)
    out.write(frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break

    fps.update()

# Finalize
fps.stop()
print(f"[INFO] Elapsed time: {fps.elapsed():.2f}")
print(f"[INFO] Approx. FPS: {fps.fps():.2f}")

cap.release()
out.release()
cv2.destroyAllWindows()
