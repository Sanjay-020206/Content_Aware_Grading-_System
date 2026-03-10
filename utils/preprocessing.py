import cv2
import numpy as np

def deskew(image: np.ndarray) -> np.ndarray:
    """
    Deskew the image using minAreaRect on contours.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    # Threshold to get text area
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Get all non-zero coordinates
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) == 0:
        return image
        
    angle = cv2.minAreaRect(coords)[-1]
    
    # Fix the angle
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
        
    (h, w) = image.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    
    return rotated

def preprocess_image(image: np.ndarray) -> np.ndarray:
    """
    Apply standard preprocessing for OCR: grayscale, noise removal, thresholding.
    Returns a binarized-like clean image suitable for OCR.
    """
    # Deskew first
    deskewed = deskew(image)
    
    # Convert to grayscale
    gray = cv2.cvtColor(deskewed, cv2.COLOR_BGR2GRAY) if len(deskewed.shape) == 3 else deskewed
    
    # Noise removal
    denoised = cv2.fastNlMeansDenoising(gray, None, 10, 7, 21)
    
    # Adaptive thresholding for uneven lighting
    thresh = cv2.adaptiveThreshold(
        denoised, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
    )
    
    # Optional: we can return the grayscaled denoised image or thresholded
    # TrOCR often performs well on slightly noisy/unthresholded images if they are clear,
    # but for consistent results across varying lighting, returning denoised gray is often safer
    # than harsh binary thresholds. Let's return the denoised grayscale.
    return denoised
