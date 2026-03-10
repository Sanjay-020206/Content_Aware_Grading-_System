import cv2
import numpy as np
from typing import List

def segment_lines(image: np.ndarray) -> List[np.ndarray]:
    """
    Segments handwritten text into individual lines using morphological operations.
    Returns a list of cropped line images.
    """
    # Ensure image is grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if len(image.shape) == 3 else image
    
    # 1. Binarize purely to find text regions (we will crop the ORIGINAL image, not this binary one)
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # 2. Horizontal Projection Profile
    # Sum the pixels in each row. A row with text will have a high sum (lots of white pixels).
    # A row with empty space between lines will have a sum near 0.
    horizontal_projection = np.sum(binary, axis=1)
    
    # Create a dynamic threshold to determine what constitutes "empty space"
    # Ignore the extreme margins which might just be noise
    line_threshold = np.max(horizontal_projection) * 0.05 
    
    line_images = []
    h, w = gray.shape
    
    in_text_block = False
    start_y = 0
    
    # Ensure diagrams don't create boxes larger than 1/3 of the page
    max_line_height = int(h * 0.3)
    min_line_height = 10
    
    # 3. Find Start/End Y-coordinates for each line
    for y, row_sum in enumerate(horizontal_projection):
        if row_sum > line_threshold and not in_text_block:
            # We hit ink, start a new bounding box
            start_y = y
            in_text_block = True
            
        elif row_sum <= line_threshold and in_text_block:
            # We hit white space, end the bounding box
            in_text_block = False
            end_y = y
            
            bh = end_y - start_y
            if min_line_height < bh < max_line_height:
                # Add tiny padding to avoid cutting off tall loops (l, h, j, y)
                y1 = max(0, start_y - 8)
                y2 = min(h, end_y + 8)
                
                # We crop the original unedited image slices directly
                line_crop = image[y1:y2, 0:w]
                line_images.append(line_crop)
                
    # Catch any block that touched the very bottom of the page
    if in_text_block:
        end_y = h
        bh = end_y - start_y
        if min_line_height < bh < max_line_height:
            y1 = max(0, start_y - 8)
            y2 = min(h, end_y + 8)
            line_crop = image[y1:y2, 0:w]
            line_images.append(line_crop)
            
    return line_images
            
    return line_images
