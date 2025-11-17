from facenet_pytorch import MTCNN
import matplotlib
import cv2


mtcnn = MTCNN(keep_all=True)

img = cv2.imread("children.jpg")
rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

boxes, probs, landmarks = mtcnn.detect(rgb, landmarks=True)

#print()
if boxes is None or len(boxes)==0:
    print("No faces detected.")
else:
    for (x1, y1, x2, y2) in boxes:
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    if landmarks is not None:
        for lm in landmarks:
            for (x,y) in lm:
                cv2.circle(img, (int(x), int(y)), 2, (255,0, 0), -1)
cv2.imshow("Detected faces", img)
cv2.waitKey(0)
