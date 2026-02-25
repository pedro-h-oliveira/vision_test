import cv2, random
from ultralytics import YOLO

model = YOLO('yolov8s.pt')
model.to('cpu')

camera = cv2.VideoCapture(0)

knownObjects = dict()
def drawDetections(img, detections, threshold):
    boxes = detections.boxes

    for box in boxes:
        if float(box.conf[0]) > threshold:
            objClass = int(box.cls[0])

            if objClass not in knownObjects.keys():
                knownObjects[objClass] = (random.randint(0,255), random.randint(0,255), random.randint(0,255))

            x1,y1,x2,y2 = map(int, box.xyxy[0])

            boxLabel = f'{detections.names[objClass]}  {round(float(box.conf[0]), 2)}'
            boxColor = knownObjects[objClass]

            cv2.rectangle(img, (x1,y1),(x2,y2), boxColor, 2)
            (fontW, fontH), baseline = cv2.getTextSize(boxLabel, cv2.FONT_HERSHEY_DUPLEX, 1, 1)

            cv2.rectangle(img, (x1,y1), (x1 + fontW, y1 - baseline - fontH), boxColor, -1)
            cv2.rectangle(img, (x1,y1), (x1 + fontW, y1 - baseline - fontH), boxColor, 2)

            cv2.putText(img, boxLabel, (x1 + 10, y1 - baseline + 5), cv2.FONT_HERSHEY_DUPLEX, 1, (0,0,0), 1)

while camera.isOpened():
    ret, frame = camera.read()

    detections = model(frame)[0]

    detectionsFrame = frame.copy()

    drawDetections(detectionsFrame, detections, .7)

    cv2.imshow('test', detectionsFrame)

    if cv2.waitKey(1) & 0xFF == ord('1'):
        break

