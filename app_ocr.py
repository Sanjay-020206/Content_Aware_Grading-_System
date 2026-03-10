import streamlit as st
from PIL import Image
import os
import tempfile
import time

from ocr_module import HandwritingOCR
from context_evaluator import ContextEvaluator
from diagram_detector import DiagramDetector
from keyword_module import KeywordEvaluator

# Page Config
st.set_page_config(page_title="AI Handwriting OCR & Evaluator", page_icon="📝", layout="wide")

# Modern Styling
st.markdown("""
<style>
    .main {
        background-color: #f8f9fa;
    }
    h1 {
        color: #2c3e50;
        text-align: center;
        padding-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #3498db;
        color: white;
        border-radius: 5px;
        padding: 0.5rem 1rem;
        font-weight: bold;
    }
    .stButton>button:hover {
        background-color: #2980b9;
        border-color: #2980b9;
        color: white;
    }
    .extracted-text-box {
        background-color: #1e1e1e;
        color: #e0e0e0;
        padding: 20px;
        border-radius: 5px;
        border: 1px solid #444;
        font-family: monospace;
        white-space: pre-wrap;
        box-shadow: 0 2px 4px rgba(0,0,0,0.2);
    }
    .score-box {
        background-color: #1e272e;
        color: #ecf0f1;
        padding: 15px;
        border-radius: 5px;
        border-left: 5px solid #3498db;
        margin-top: 15px;
        font-size: 1.1em;
    }
</style>
""", unsafe_allow_html=True)

st.title("📝 AI Handwritten Answer OCR & Evaluator")
st.markdown("Upload a handwritten answer sheet against An Expected Answer to seamlessly check for semantic meaning.")

# Load models
@st.cache_resource(show_spinner="Loading TrOCR Handwriting Model... (This takes a moment)")
def load_ocr_model():
    return HandwritingOCR()

@st.cache_resource(show_spinner="Loading Semantic Similarity Model...")
def load_context_model():
    return ContextEvaluator()

@st.cache_resource(show_spinner="Initializing Diagram/CV Modules...")
def load_diagram_model():
    return DiagramDetector()

@st.cache_resource(show_spinner="Loading Keyword NLP Engine...")
def load_keyword_model():
    return KeywordEvaluator()

try:
    ocr_model = load_ocr_model()
    context_model = load_context_model()
    diagram_model = load_diagram_model()
    keyword_model = load_keyword_model()
    models_loaded = True
except Exception as e:
    st.error(f"Failed to load models: {e}")
    models_loaded = False

# Layout
col1, col2 = st.columns([1, 1])

with col1:
    st.markdown("### 1. Verification Inputs")
    
    st.markdown("**Expected Faculty Answer**")
    expected_file = st.file_uploader("Upload Model Answer (PDF)", type=["pdf"])
    
    expected_answer_text = ""
    if expected_file:
        try:
            import fitz
            doc = fitz.open(stream=expected_file.read(), filetype="pdf")
            for page in doc:
                expected_answer_text += page.get_text() + "\n"
            st.success("Successfully extracted text from Expected Answer PDF!")
        except Exception as e:
            st.error(f"Error reading PDF: {e}")
            
    expected_answer = st.text_area(
        "Or manually adjust/enter the correct answer:",
        value=expected_answer_text.strip(),
        height=150,
        placeholder="Enter the correct answer here. The AI will evaluate the uploaded text against this meaning."
    )
    
    st.markdown("---")
    
    st.markdown("**Student Answer Sheet**")
    uploaded_file = st.file_uploader("Choose a handwritten image or PDF...", type=["jpg", "jpeg", "png", "pdf"])
    
    if uploaded_file is not None:
        if uploaded_file.name.lower().endswith(('.png', '.jpg', '.jpeg')):
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Answer Sheet", use_container_width=True)
        else:
            st.info("PDF Document Uploaded - Click 'Evaluate Now' on the right to start extraction.")

with col2:
    st.markdown("### 2. Extracted Text & Grading")
    
    if uploaded_file is not None and models_loaded:
        if st.button("Evaluate Now", type="primary"):
            if not expected_answer.strip():
                st.warning("Please provide an Expected Answer to evaluate against!")
            else:
                with st.spinner("Analyzing handwriting formatting and running inference..."):
                    try:
                        import fitz
                        import uuid
                        start_time = time.time()
                        extracted_text = ""
                        has_diagram = False
                        
                        if uploaded_file.name.lower().endswith(".pdf"):
                            doc = fitz.open(stream=uploaded_file.getvalue(), filetype="pdf")
                            # Extract rendering at an optimized DPI to save scaling logic and speed up inference
                            for page_num in range(len(doc)):
                                page = doc.load_page(page_num)
                                pix = page.get_pixmap(dpi=150)
                                
                                tmp_path = f"temp_page_{uuid.uuid4().hex}.png"
                                pix.save(tmp_path)
                                    
                                if diagram_model.detect_diagram(tmp_path):
                                    has_diagram = True
                                    
                                extracted_text += ocr_model.extract_text_from_image(tmp_path) + "\n"
                                
                                try:
                                    os.unlink(tmp_path)
                                except Exception as cleanup_err:
                                    print(f"Warning: could not delete {tmp_path} - {cleanup_err}")
                        else:
                            tmp_path = f"temp_img_{uuid.uuid4().hex}.jpg"
                            with open(tmp_path, "wb") as f:
                                f.write(uploaded_file.getvalue())

                            if diagram_model.detect_diagram(tmp_path):
                                has_diagram = True
                                
                            extracted_text = ocr_model.extract_text_from_image(tmp_path)
                            
                            try:
                                os.unlink(tmp_path)
                            except Exception as cleanup_err:
                                print(f"Warning: could not delete {tmp_path} - {cleanup_err}")
                        
                        # 2. Evaluation
                        if extracted_text.strip():
                            st.markdown(f'<div class="extracted-text-box">{extracted_text}</div>', unsafe_allow_html=True)
                            
                            score = context_model.evaluate_similarity(expected_answer, extracted_text)
                            label = context_model.generate_score_label(score)
                            
                            req_diagram = diagram_model.expects_diagram(expected_answer)
                            
                            f_kws, t_kws, kw_cov, missing_kws = keyword_model.evaluate_keywords(expected_answer, extracted_text)
                            
                            diagram_status = ""
                            if req_diagram:
                                if has_diagram:
                                    diagram_status = "<span style='color: #2ecc71;'><b>Yes (Detected correctly)</b></span>"
                                else:
                                    diagram_status = "<span style='color: #e74c3c;'><b>No (Missing requested diagram)</b></span>"
                            else:
                                if has_diagram:
                                    diagram_status = "<span style='color: #f39c12;'><b>Yes (Extra drawing detected)</b></span>"
                                else:
                                    diagram_status = "<span>No (None expected)</span>"
                            
                            end_time = time.time()
                            st.success(f"Grading complete in {end_time - start_time:.2f} seconds!")
                            
                            missing_str = ", ".join(missing_kws) if missing_kws else "None"
                            
                            score_html = f"""
                            <div class="score-box">
                                <strong>Context Similarity Score:</strong> {score} ({score*100:.2f}%)<br>
                                <strong>Technical Keyword Match:</strong> {f_kws}/{t_kws} expected words ({kw_cov*100:.1f}%)<br>
                                <strong>Missing Core Concepts:</strong> <span style='color: #e74c3c;'>{missing_str}</span><br>
                                <strong>Diagram Expected by Question:</strong> {"Yes" if req_diagram else "No"}<br>
                                <strong>Student Diagram Found:</strong> {diagram_status}<br><br>
                                <strong>System Grade:</strong> {label}
                            </div>
                            """
                            st.markdown(score_html, unsafe_allow_html=True)
                            
                        else:
                            st.warning("No readable text could be found in this image.")
                            
                    except Exception as e:
                        st.error(f"Error during extraction/evaluation: {e}")
    elif not models_loaded:
        st.info("Waiting for models to load...")
    else:
        st.info("Please provide the model answer and upload an image to see the grading.")
