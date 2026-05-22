# import cv2
# import numpy as np
#
# # Load grayscale image
# img = cv2.imread('/home/pet/Downloads/0069.png', cv2.IMREAD_GRAYSCALE)
#
# # Increase brightness by adding a constant value
# brighter = cv2.add(img, 20)  # 50 = brightness increment (0–255 range)
#
# cv2.imshow('Original', img)
# cv2.imshow('Brighter', brighter)
# cv2.waitKey(0)
# cv2.destroyAllWindows()

import cv2
import numpy as np

# Load grayscale image
gray = cv2.imread('/home/pet/Downloads/0069.png', cv2.IMREAD_GRAYSCALE).astype(np.float32)

# Compute lower and upper percentiles (e.g. keep 1%–99%)
low, high = np.percentile(gray, (1, 99))

# Clip and normalize
clipped = np.clip(gray, low, high)
clipped = ((clipped - low) / (high - low) * 255).astype(np.uint8)

# Apply heatmap
heatmap = cv2.applyColorMap(clipped, cv2.COLORMAP_TURBO)

cv2.imwrite('heatmap_clean.jpg', heatmap)
cv2.imshow('Heatmap (Outliers Removed)', heatmap)
cv2.waitKey(0)
cv2.destroyAllWindows()
