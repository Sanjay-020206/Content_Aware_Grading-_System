import cv2
import torch
from transformers import TrOCRProcessor, VisionEncoderDecoderModel
from PIL import Image
import numpy as np

from utils.preprocessing import deskew
from utils.segmentation import segment_lines

class HandwritingOCR:
    def __init__(self, model_name='microsoft/trocr-large-handwritten'):
        print(f"Loading {model_name}...")
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.processor = TrOCRProcessor.from_pretrained(model_name)
        self.model = VisionEncoderDecoderModel.from_pretrained(model_name).to(self.device)
        print("Model loaded successfully.")

    def extract_text_from_image(self, image_path: str) -> str:
        """
        Extract handwritten text from an image by segmenting lines
        and processing each line through TrOCR.
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image at {image_path}")

        # 1. Deskew the original BGR image
        deskewed_image = deskew(image)
        
        # 2. Segment into lines
        # segment_lines expects BGR and returns BGR crops
        lines_bgr = segment_lines(deskewed_image)
        
        if not lines_bgr:
            return ""

        full_text = []

        # 3. Process each line
        for line_img in lines_bgr:
            # Convert OpenCV BGR format to RGB for PIL/TrOCR
            line_rgb = cv2.cvtColor(line_img, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(line_rgb)
            
            # Predict text (Optimized generation params for speed)
            pixel_values = self.processor(pil_image, return_tensors="pt").pixel_values.to(self.device)
            
            with torch.no_grad():
                generated_ids = self.model.generate(
                    pixel_values, 
                    max_new_tokens=64, 
                    num_beams=1, 
                    do_sample=False, 
                    use_cache=True
                ) 
                
            generated_text = self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            
            if generated_text.strip():
                full_text.append(generated_text.strip())
            
        return "\n".join(full_text)

if __name__ == "__main__":
    import sys
    ocr = HandwritingOCR()
    if len(sys.argv) > 1:
        text = ocr.extract_text_from_image(sys.argv[1])
        print("\n--- Extracted Text ---")
        print(text)
        print("----------------------")
    else:
        print("\nOCR Module is ready to use! Run the script with an image path to test extraction.")
