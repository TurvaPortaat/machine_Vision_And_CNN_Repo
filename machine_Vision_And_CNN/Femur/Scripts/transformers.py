import cv2
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt

img = Image.open("car.png")
plt.imshow(img)
plt.show()

img = np.array(img)

def img_transformer(image,kernel):
    h, w = image.shape
    kh, kw = kernel.shape
    out_h = h - kh + 1
    out_w = w - kw + 1

    output = np.zeros((out_h, out_w), dtype=np.float32)

    for i in range(out_h):
        for j in range(out_w):
            reg = image[i: i + kh, j: j + kw]
            output[i, j] = np.sum(reg * kernel)

    return output


def rgb_img_transformer(gray_img, filter):
    out = []
    for i in range (3):
        out.append(img_transformer(gray_img[:, :, i], filter))

    a = np.stack(out, axis=-1)
    return a


##### Blurring #####
kernel_avg = np.ones((3, 3), np.float32) / 9
blured_img = rgb_img_transformer(img, kernel_avg)
blured_img_2 = rgb_img_transformer(blured_img, kernel_avg)
blured_img_3 = rgb_img_transformer(blured_img_2, kernel_avg)

result = np.clip(blured_img_3, 0, 255).astype(np.uint8)

##### Gaussian Blur #####


plt.imshow(result)
plt.show()
