import os
import numpy as np
from pydicom import dcmread
import matplotlib.pyplot as plt

# 1. Read the DICOM-file
ds = dcmread("data/dicoms/4.dcm")
img = ds.pixel_array # X-ray as a Numpy array

def read_pts(points_file):
    line_count = 0
    x = []
    y = []
    with open(points_file) as fp:
        for line in fp:
            if line_count >= 1:
                end_point = 151
            if 3 <= line_count < end_point:
                x_temp = line.split(" ")[0]
                y_temp = line.split(" ")[1]
                y_temp = y_temp.replace("\n", "")
                x.append((float(x_temp)))
                y.append((float(y_temp)))
            line_count += 1
    return x, y

# 2. Landmark-points?
Xs, Ys = read_pts("data/landmarks/4.pts")

# 3. Show image and points
plt.imshow(img, cmap='gray')
plt.scatter(Xs, Ys, c='red')
plt.show()

# 4. count the ROI box
pixel_spacing = np.array(ds.PixelSpacing, dtype=float) # [row_mm, col_mm]
margin_px_y = int(round(10.0 / pixel_spacing[0])) # 10 mm / row_mm
margin_px_x = int(round(10.0 / pixel_spacing[1])) # 10mm / col_mm

x1 = int(np.floor(min(Xs)-margin_px_x))
x2 = int(np.ceil(max(Xs)+margin_px_x))
y1 = int(np.floor(min(Ys)-margin_px_y))
y2 = int(np.ceil(max(Ys)+margin_px_y))

# 5 crop?
roi = img[int(y1):int(y2), int(x1):int(x2)]

# 6
plt.imsave("out/1_L.png", roi, cmap="gray")

dicom_dir = 'data/dicoms'
landmarks_dir = 'data/landmarks'

for dcm in os.listdir(dicom_dir):
    dcm_name = os.path.splitext(dcm)[0]

    dcm_path = os.path.join(dicom_dir, dcm_name)
    dicom_data = dcmread(dcm_path)

    landmark_path = os.path.join(landmarks_dir, f"{dcm_name}.pts")
    Xs, Ys = read_pts(landmark_path)

    ############## Showing the original img ###############
    plt.imshow(dicom_data.pixel_array, cmap=plt.cm.gray)
    plt.title(f"Patient ID: {dicom_data.PatientID}")
    plt.show()

    ############## Showing a desired point ###############
    plt.imshow(dicom_data.pixel_array, cmap=plt.cm.gray)
    plt.scatter([10], [10], c='red', marker='.', s=50)
    plt.title(f"Patient ID: {dicom_data.PatientID}")
    plt.show()

    ############# Pixel-based Cropping #########
    cropped_image = dicom_data.pixel_array[10:500, 10:500]
    plt.imshow(cropped_image, cmap=plt.cm.gray)
    plt.show()

    ############# Pixel Spacing-based Cropping ############
    desired_crop_size_mm = 100
    pixel_spacing = dicom_data.PixelSpacing  # This returns the pixel spacing in mm
    pixel_spacing_mm = np.array(pixel_spacing, dtype=float)

    crop_size_pixels = desired_crop_size_mm / pixel_spacing_mm  # Size in pixels

    cropped_image = dicom_data.pixel_array[10:int(crop_size_pixels[0]), 10:int(crop_size_pixels[1])]
    plt.imshow(cropped_image, cmap=plt.cm.gray)
    plt.show()

    ############# Saving the cropped image ##############
    output_filename = os.path.join('data', f"{dcm_name}_cropped.png")
    plt.imsave(output_filename, cropped_image, cmap='gray')

    plt.imshow(dicom_data.pixel_array, cmap=plt.cm.gray)
    plt.scatter(Xs[: 73], Ys[: 73], c='green', marker='.', s=10)
    plt.scatter(Xs[74:], Ys[74:], c='blue', marker='.', s=10)
    plt.title(f"Patient ID: {dicom_data.PatientID}")
    plt.show()

    print()
