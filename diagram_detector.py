import cv2
import numpy as np

class DiagramDetector:
    def expects_diagram(self, expected_answer_text: str) -> bool:
        """
        Analyzes the contextual "Expected Model Answer" text to determine if checking for a 
        diagram is actually necessary. 
        """
        # Common keywords that imply the student must draw something
        keywords = ['diagram', 'graph', 'figure', 'flowchart', 'sketch', 'draw', 'plot', 'architecture', 'chart']
        expected_lower = expected_answer_text.lower()
        for kw in keywords:
            if kw in expected_lower:
                return True
        return False

    def detect_diagram(self, image_path: str) -> bool:
        """
        Uses OpenCV contour analysis to detect if a diagram/graph is physically present 
        in the student's answer sheet image.
        """
        image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            return False

        # Apply Gaussian Blur to smooth noise
        blurred = cv2.GaussianBlur(image, (5, 5), 0)

        # Edge detection using Canny
        edges = cv2.Canny(blurred, 50, 150)

        # Dilate edges to connect nearby diagram strokes into cohesive blobs
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
        dilated = cv2.dilate(edges, kernel, iterations=2)

        # Find heavily dense contours
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        (h, w) = image.shape
        total_area = h * w

        for contour in contours:
            x, y, bw, bh = cv2.boundingRect(contour)
            area = bw * bh
            
            # Distinguish diagrams from text lines:
            # - Text lines are usually very short in height compared to width.
            # - Diagrams occupy a significant area block of the page (usually > 4% of total page size).
            # - Diagrams have a balanced aspect ratio compared to a squiggly line of writing.
            
            if area > total_area * 0.04:  # Bounding box covers more than 4% of the page
                aspect_ratio = bw / float(bh)
                
                # Exclude long thin lines that might be margins or borders
                if 0.3 < aspect_ratio < 3.0:
                    return True

        return False
