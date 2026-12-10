import numpy as np
import cv2
import matplotlib.pyplot as plt

img_path = "Images/WhatsApp Image 2026-10-26 at 4.49.00 PM.jpeg"
img_path1 = "Images/72751c77-8a87-4b59-8dc6-b1d2a8a43234.png"
img_path2 = "Images/images (2).jpg"
img_path3 = "Images/driver-s-perspective-shot-wide-asphalt-expressway-marked-white-dashed-lane-lines-concrete-guardrails-green-foliage-465613730.webp"
img_bgr = cv2.imread(img_path)
if img_bgr is None:
    raise FileNotFoundError("Unable to load image")


img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

img_blur = cv2.GaussianBlur(img_rgb,(3,3),0)

img = cv2.cvtColor(img_blur, cv2.COLOR_RGB2HSV)

yellow_mask=cv2.inRange(img,(15,100,180),(45,255,255))


white_mask = cv2.inRange(img,(0,0,200),(179,49,255))
wymask=cv2.bitwise_or(white_mask,yellow_mask)
wymaskblur=cv2.GaussianBlur(wymask,(5,5),0)

wylane = cv2.bitwise_and(img_rgb, img_rgb, mask=wymask)
wycanny = cv2.Canny(wymaskblur, 50, 150)

#region of interest
height,width = wycanny.shape
ROImask = np.zeros_like(wycanny)

points=np.array([[0, height - 1],[int(width * 0.43), int(height * 0.55)],[int(width * 0.57), int(height * 0.55)],[width - 1, height - 1]], dtype=np.int32)

cv2.fillPoly(ROImask, [points], 255)

roi_canny = cv2.bitwise_and(wycanny, ROImask)
roi_lanes = cv2.bitwise_and(wylane,wylane,mask=ROImask)

#printing stuff
plt.figure(figsize=(12,5))
p=3
q=3

plt.subplot(p,q,1)
plt.imshow(img_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(p,q,2)
plt.imshow(img_blur)
plt.title("Blurred image")
plt.axis("off")

plt.subplot(p,q,3)
plt.imshow(wycanny, cmap='gray',interpolation='nearest')
plt.title("Canny lanes")
plt.axis("off")

plt.subplot(p,q,4)
plt.imshow(wymask, cmap='gray')
plt.title("mask")
plt.axis("off")

plt.subplot(p,q,5)
plt.imshow(wymaskblur, cmap='gray')
plt.title("blurred mask")
plt.axis("off")

plt.subplot(p,q,6)
plt.imshow(ROImask,cmap='gray')
plt.title("Region Of Interest")
plt.axis("off")

plt.subplot(p,q,7)
plt.imshow(wylane, cmap='gray')
plt.title("Lanes")
plt.axis("off")


plt.subplot(p,q,8)
plt.imshow(roi_lanes)
plt.title("ROI-masked Lanes")
plt.axis("off")

plt.subplot(p,q,9)
plt.imshow(roi_canny,cmap="gray",interpolation='nearest')
plt.title("ROI-masked Canny")
plt.axis("off")


plt.tight_layout()
plt.savefig("screenshots/result1.png", dpi=200)
plt.show()