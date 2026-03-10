# Context-Based Grading System 📝

An intelligent, AI-powered automated grading application designed to evaluate handwritten student answer sheets against an expected model answer. This system moves beyond simple keyword matching to actually understand the semantic context of a student's answer, while simultaneously analyzing included diagrams.

## 🌟 Key Features

*   **Handwriting OCR**: Extracts handwritten text from images and multi-page PDFs using the advanced `TrOCR` (Transformer-based Optical Character Recognition) model via Hugging Face.
*   **Semantic Context Evaluation**: Generates a Context Similarity Score (0-100%) by comparing the student's extracted text against the Faculty's Model Answer using `Sentence-BERT`.
*   **Technical Keyword Matching**: Identifies core technical concepts from the model answer and checks for their presence (or semantic equivalents) in the student's answer using `NLTK` and `spaCy`.
*   **Diagram Detection & Structural Accuracy**: 
    *   Automatically determines if the question expects a diagram based on keyword analysis.
    *   Detects drawn diagrams on the student's answer sheet.
    *   Compares the student's diagram against a provided Model Reference Diagram using **OpenCV ORB feature matching** to provide a Diagram Accuracy Score.
*   **Multi-Student Batch Evaluation**: Upload multiple student answer scripts at once. The system evaluates them sequentially and renders a comprehensive performance dashboard.

## 📊 Evaluation Metrics & Weighted Scoring

The system calculates a unified **Total Score (out of 100%)** based on weighted metrics:
*   **Context Sync (60%)**: How well the student conveyed the core meaning of the model answer.
*   **Keyword Coverage (30%)**: The proportion of essential technical vocabulary used.
*   **Diagram Accuracy (10%)**: Extent to which the drawn diagram functionally matches the model diagram. *(Note: If the question does not require a diagram, the weight shifts to 70% Context and 30% Keywords).*

## 🛠️ Tech Stack & Dependencies

*   **UI/Frontend**: Streamlit
*   **Machine Learning / NLP**: PyTorch, Hugging Face Transformers (`microsoft/trocr-base-handwritten`, `sentence-transformers/all-MiniLM-L6-v2`), NLTK, spaCy.
*   **Computer Vision**: OpenCV (`cv2`), Pillow.
*   **Document Processing**: PyMuPDF (`fitz`).
*   **Analytics**: Pandas (DataFrames & dashboard rendering).

## 🚀 How to Run Locally

### Prerequisites
1. Ensure you have Python 3.9+ installed.
2. Clone this repository to your local machine:
   ```bash
   git clone https://github.com/Vignesh-V06/Context-Based-Grading_system.git
   cd Context-Based-Grading_system
   ```

### Setup Virtual Environment
Run the following commands in your terminal:
```bash
# Create a virtual environment
python -m venv .venv

# Activate the virtual environment (Windows)
.\.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

*(Note: You will also need to download the English language model for spaCy by running: `python -m spacy download en_core_web_sm`)*

### Start the Application
You can start the Streamlit UI using the included batch script:
```bash
.\run_streamlit_ocr.bat
```
Or simply run:
```bash
streamlit run app_ocr.py
```
The application will open in your default browser at `http://localhost:8501`.

## 💡 How to Use the App
1. **Provide the Expected Answer**: Upload a PDF or type the text of the model answer.
2. **(Optional) Upload Model Diagram**: Provide a reference image of the expected drawing.
3. **Upload Student Answer Sheets**: Upload one or multiple handwritten images/PDFs.
4. **Evaluate All**: Click the grade button. The AI will extract the handwriting, compare the context and diagrams, and output a detailed analytical dashboard containing Class Averages, distribution charts, and individual metrics!
