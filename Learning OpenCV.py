import cv2
import numpy as np
import matplotlib.pyplot as plt
import os

image_path = "C:/Users/Naveen/Downloads/Sample_CV.webp"
img = cv2.imread(image_path)
img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

print(img_hsv[0][0])

plt.figure(figsize=(12, 5))

plt.subplot(2, 2, 1)
plt.imshow(img_rgb)
plt.title("Original Image (RGB)")
plt.axis("on")

plt.subplot(2, 2, 2)
plt.imshow(img_gray, cmap='gray')
plt.title("Grayscale Image")
plt.axis("off")

plt.subplot(2,2,3)
plt.imshow(img_hsv)
plt.title("HSV Image")


plt.tight_layout()
plt.show()