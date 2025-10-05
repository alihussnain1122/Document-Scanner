import cv2 as cv
import numpy as np

# ---- Function to reorder points ----
def reorder(points):
    points = points.reshape((4, 2))
    newPoints = np.zeros((4, 2), dtype=np.float32)

    add = points.sum(1)
    diff = np.diff(points, axis=1)

    newPoints[0] = points[np.argmin(add)]     # top-left
    newPoints[2] = points[np.argmax(add)]     # bottom-right
    newPoints[1] = points[np.argmin(diff)]    # top-right
    newPoints[3] = points[np.argmax(diff)]    # bottom-left

    return newPoints

# ---- Load image ----
img = cv.imread(r'D:\\MY-CS\\SMESS-4\DAA\\da.jpg')
if img is None:
    print("Error: Could not load image")
    exit()

# Resize with better aspect ratio preservation
h, w = img.shape[:2]
scale = 500 / h
img = cv.resize(img, (int(w * scale), 500))
orig = img.copy()

# ---- Enhanced Preprocessing ----
gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

# Bilateral filter preserves edges better than Gaussian
blur = cv.bilateralFilter(gray, 9, 75, 75)

# Multiple edge detection attempts
edges = cv.Canny(blur, 30, 100)

# Dilate to close gaps
kernel = np.ones((5,5), np.uint8)
edges = cv.dilate(edges, kernel, iterations=1)

# ---- Contours ----
contours, _ = cv.findContours(edges, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
contours = sorted(contours, key=cv.contourArea, reverse=True)[:5]  # Top 5 only

docContour = None
for c in contours:
    peri = cv.arcLength(c, True)
    approx = cv.approxPolyDP(c, 0.02 * peri, True)
    if len(approx) == 4:
        docContour = approx
        break

if docContour is None:
    print("Warning: No document detected, using full image")
    h, w = img.shape[:2]
    docContour = np.array([[0,0], [w,0], [w,h], [0,h]], dtype=np.float32)
else:
    docContour = docContour.reshape(4, 2).astype(np.float32)

# ---- Warp ----
pts1 = reorder(docContour)

# Calculate better dimensions based on document aspect ratio
widthA = np.linalg.norm(pts1[0] - pts1[1])
widthB = np.linalg.norm(pts1[2] - pts1[3])
heightA = np.linalg.norm(pts1[0] - pts1[3])
heightB = np.linalg.norm(pts1[1] - pts1[2])

maxWidth = int(max(widthA, widthB))
maxHeight = int(max(heightA, heightB))

# Standard A4 aspect ratio
if maxHeight > maxWidth:
    width, height = 600, 800
else:
    width, height = 800, 600

pts2 = np.float32([[0,0],[width,0],[width,height],[0,height]])

matrix = cv.getPerspectiveTransform(pts1, pts2)
warp = cv.warpPerspective(orig, matrix, (width, height))

# ---- CamScanner-like Enhancement ----
warp_gray = cv.cvtColor(warp, cv.COLOR_BGR2GRAY)

# Increase contrast
clahe = cv.createCLAHE(clipLimit=3.0, tileGridSize=(8,8))
enhanced = clahe.apply(warp_gray)

# Denoise
denoised = cv.fastNlMeansDenoising(enhanced, None, 10, 7, 21)

# Adaptive threshold with better parameters
scanned = cv.adaptiveThreshold(denoised, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, 
                               cv.THRESH_BINARY, 15, 10)

# Optional: slight sharpening
kernel_sharp = np.array([[-1,-1,-1],
                         [-1, 9,-1],
                         [-1,-1,-1]])
scanned = cv.filter2D(scanned, -1, kernel_sharp)

# ---- Show Results ----
cv.imshow("Original", orig)
cv.imshow("Edges (debug)", edges)
cv.imshow("Warped", warp)
cv.imshow("Scanned Effect", scanned)
cv.waitKey(0)
cv.destroyAllWindows()