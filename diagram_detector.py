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

    def compare_diagrams(self, student_img_path: str, model_img_path: str) -> dict:
        """
        Compares the student's diagram against the expected model diagram using
        ORB feature matching. Returns a similarity dictionary.
        """
        # Read images in grayscale
        img1 = cv2.imread(student_img_path, cv2.IMREAD_GRAYSCALE)
        img2 = cv2.imread(model_img_path, cv2.IMREAD_GRAYSCALE)

        if img1 is None or img2 is None:
            return {"score": 0.0, "label": "Error Reading Images"}

        # Initialize ORB detector
        orb = cv2.ORB_create(nfeatures=1500)

        # Find keypoints and descriptors
        kp1, des1 = orb.detectAndCompute(img1, None)
        kp2, des2 = orb.detectAndCompute(img2, None)

        if des1 is None or des2 is None or len(kp1) < 10 or len(kp2) < 10:
            return {"score": 0.0, "label": "No Features Detected"}

        # Create BFMatcher
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        # Match descriptors
        matches = bf.match(des1, des2)

        # Sort them in the order of their distance (lower is better)
        matches = sorted(matches, key=lambda x: x.distance)

        # Calculate a similarity score based on good matches
        # Consider matches with distance < 50 as "good"
        good_matches = [m for m in matches if m.distance < 50]
        
        # Calculate ratio of good matches to total expected features (or matched features)
        # Hand-drawn diagrams won't match perfectly, so we use a generous heuristic
        match_ratio = len(good_matches) / max(len(kp2), 1)  # Compare against expected features
        
        # Scale score to be more human-readable (0-1)
        # Note: Even good hand-drawn diagrams might only have a 5-15% exact feature match ratio 
        # compared to a digital original due to ORB's strictness.
        scaled_score = min(match_ratio * 5.0, 1.0) # Multiply to boost hand-drawn scores
        
        # Alternative metric: ratio of number of good matches directly
        if len(good_matches) > 50:
            scaled_score = max(scaled_score, 0.9)
        elif len(good_matches) > 30:
            scaled_score = max(scaled_score, 0.7)
        elif len(good_matches) > 15:
            scaled_score = max(scaled_score, 0.5)
            
        label = "Poor Match"
        if scaled_score >= 0.8:
            label = "Excellent Match"
        elif scaled_score >= 0.5:
            label = "Good Match"
        elif scaled_score >= 0.3:
            label = "Partial Match"

        return {
            "score": round(scaled_score, 2),
            "label": label,
            "good_matches_count": len(good_matches)
        }

