#import cv2 //Not allowed in homework!
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.image import imread

#image_array = cv2.imread('Images/tiger.jpg')
image_array = imread('Images/tiger.jpg')

print(image_array.shape)

#(W:380, H:600, 3)

plt.imshow(image_array)#; pts = plt.ginput(2) #(x,y)=184.2, 113.2)
#y150-100? x150-300?
#x1:290 y1:110 (oikea yläkulma) + x2:290 y2:139 (oikea alakulma) + x3:181 y3:139 (vasen alakulma) + x4:181 y4:110 (vasen yläkulma)

out = image_array.copy()
RED = np.array([1.0, 0.0, 0.0], dtype=image_array.dtype)
top, left, bottom, right = 110, 181, 139, 290

t = 2 # line thickness is two
out[110:110+t, 181:290+1, :] = RED  #upper
out[139-t+1:139+1, 181:290+1, :] = RED #lower
out[110:139+1, 181:181+t, :] = RED #left
out[110:139+1, 290-t+1:290+1 :] = RED #right

print("Image shape:", image_array.shape)
print("Box (top,left,bottom,right):", (top, left, bottom, right))

#plt.show()

#part = image_array[140: 160, 355:365, :] class things
plt.imshow(out)

plt.show()

# This is the course work of Kirsi Laaksonen in 2025