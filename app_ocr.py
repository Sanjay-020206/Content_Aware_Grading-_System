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

# Temporarily removed cache so the new method is loaded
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
    
    st.markdown("**Expected Diagram (Optional)**")
    model_diagram_file = st.file_uploader("Upload Model Diagram for Comparison", type=["jpg", "jpeg", "png"])
    if model_diagram_file:
        st.image(Image.open(model_diagram_file), caption="Expected Diagram", use_container_width=True)
    
    st.markdown("---")
    
    st.markdown("**Student Answer Sheets**")
    uploaded_files = st.file_uploader(
        "Upload one or more handwritten images/PDFs...", 
        type=["jpg", "jpeg", "png", "pdf"],
        accept_multiple_files=True
    )

with col2:
    st.markdown("### 2. Batch Evaluation & Dashboard")
    
    if uploaded_files and models_loaded:
        if st.button("Evaluate All", type="primary"):
            if not expected_answer.strip():
                st.warning("Please provide an Expected Answer to evaluate against!")
            else:
                import fitz
                import uuid
                import pandas as pd
                
                start_time = time.time()
                results = []
                
                # Save model diagram if uploaded
                model_diagram_path = None
                if model_diagram_file:
                    model_diagram_path = f"temp_model_img_{uuid.uuid4().hex}.jpg"
                    with open(model_diagram_path, "wb") as f:
                        f.write(model_diagram_file.getvalue())

                progress_bar = st.progress(0)
                status_text = st.empty()
                
                total_files = len(uploaded_files)
                req_diagram = diagram_model.expects_diagram(expected_answer)

                for i, uploaded_file in enumerate(uploaded_files):
                    status_text.text(f"Analyzing {uploaded_file.name} ({i+1}/{total_files})....")
                    extracted_text = ""
                    has_diagram = False
                    student_diagram_path = None
                    
                    try:
                        if uploaded_file.name.lower().endswith(".pdf"):
                            doc = fitz.open(stream=uploaded_file.getvalue(), filetype="pdf")
                            for page_num in range(len(doc)):
                                page = doc.load_page(page_num)
                                pix = page.get_pixmap(dpi=150)
                                
                                tmp_path = f"temp_page_{uuid.uuid4().hex}.png"
                                pix.save(tmp_path)
                                    
                                if diagram_model.detect_diagram(tmp_path):
                                    has_diagram = True
                                    if student_diagram_path is None:
                                        student_diagram_path = tmp_path
                                    
                                extracted_text += ocr_model.extract_text_from_image(tmp_path) + "\n"
                                
                                try:
                                    if tmp_path != student_diagram_path:
                                        os.unlink(tmp_path)
                                except:
                                    pass
                        else:
                            tmp_path = f"temp_img_{uuid.uuid4().hex}.jpg"
                            with open(tmp_path, "wb") as f:
                                f.write(uploaded_file.getvalue())

                            if diagram_model.detect_diagram(tmp_path):
                                has_diagram = True
                                student_diagram_path = tmp_path
                                
                            extracted_text = ocr_model.extract_text_from_image(tmp_path)
                            
                            try:
                                if tmp_path != student_diagram_path:
                                    os.unlink(tmp_path)
                            except:
                                pass
                        
                        # Evaluation
                        if extracted_text.strip():
                            # 1. Context Score
                            context_score = context_model.evaluate_similarity(expected_answer, extracted_text)
                            
                            # 2. Keyword Coverage
                            f_kws, t_kws, kw_cov, missing_kws = keyword_model.evaluate_keywords(expected_answer, extracted_text)
                            
                            # 3. Diagram Score
                            diagram_score = 0.0
                            diagram_label = "N/A"
                            if req_diagram:
                                if has_diagram:
                                    if model_diagram_path and student_diagram_path:
                                        comparison = diagram_model.compare_diagrams(student_diagram_path, model_diagram_path)
                                        diagram_score = comparison['score']
                                        diagram_label = comparison['label']
                                    else:
                                        diagram_score = 1.0 # Give full credit if no model to compare against but detected
                                        diagram_label = "Detected (No Model)"
                                else:
                                    diagram_score = 0.0
                                    diagram_label = "Missing"

                            # Calculate Final Aggregate Score (out of 100)
                            # Weights: Context=60%, Keywords=30%, Diagram=10% (if required)
                            if req_diagram:
                                final_score = (context_score * 60) + (kw_cov * 30) + (diagram_score * 10)
                            else:
                                # Distribute weights if diagram isn't required
                                final_score = (context_score * 70) + (kw_cov * 30)
                                
                            results.append({
                                "Student Name": uploaded_file.name.rsplit('.', 1)[0],
                                "Total Score (%)": round(final_score, 1),
                                "Context Sync (%)": round(context_score * 100, 1),
                                "Keywords Found": f"{f_kws}/{t_kws}",
                                "Diagram Status": diagram_label,
                                "System Grade": context_model.generate_score_label(final_score / 100.0)
                            })
                        else:
                            results.append({
                                "Student Name": uploaded_file.name.rsplit('.', 1)[0],
                                "Total Score (%)": 0,
                                "Context Sync (%)": 0,
                                "Keywords Found": "0",
                                "Diagram Status": "No Text Found",
                                "System Grade": "Fail"
                            })
                            
                    except Exception as e:
                        print(f"Error processing {uploaded_file.name}: {e}")
                        results.append({
                                "Student Name": uploaded_file.name.rsplit('.', 1)[0],
                                "Total Score (%)": 0,
                                "Context Sync (%)": 0,
                                "Keywords Found": "Error",
                                "Diagram Status": "Error",
                                "System Grade": "Error"
                        })
                    finally:
                        # Cleanup student diagram 
                        try:
                            if student_diagram_path and os.path.exists(student_diagram_path):
                                os.unlink(student_diagram_path)
                        except:
                            pass
                        
                    progress_bar.progress((i + 1) / total_files)
                
                # Cleanup model
                try:
                    if model_diagram_path and os.path.exists(model_diagram_path):
                        os.unlink(model_diagram_path)
                except:
                    pass

                end_time = time.time()
                status_text.empty()
                progress_bar.empty()
                st.success(f"Batch Grading complete in {end_time - start_time:.2f} seconds!")

                if results:
                    df = pd.DataFrame(results)
                    
                    # Dashboard Metrics
                    avg_score = df["Total Score (%)"].mean()
                    high_score = df["Total Score (%)"].max()
                    low_score = df["Total Score (%)"].min()
                    
                    st.markdown("#### Class Performance Insights")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Average Score", f"{avg_score:.1f}%")
                    m2.metric("Highest Score", f"{high_score:.1f}%")
                    m3.metric("Lowest Score", f"{low_score:.1f}%")
                    
                    st.markdown("#### Score Distribution")
                    chart_df = df.set_index("Student Name")[["Total Score (%)"]]
                    st.bar_chart(chart_df)

                    st.markdown("#### Detailed Grades")
                    st.dataframe(df, use_container_width=True)

    elif not models_loaded:
        st.info("Waiting for models to load...")
    else:
        st.info("Please provide the model answers and upload student scripts to see the dashboard.")
