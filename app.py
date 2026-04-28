import streamlit as st
import fitz
import re
import torch
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

try:
    import pytesseract
    from PIL import Image
    OCR_AVAILABLE = True
except:
    OCR_AVAILABLE = False

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI PDF Q&A Assistant",
    page_icon="📄",
    layout="wide"
)

# ---------------- UI CSS ----------------
st.markdown("""
<style>

/* Hide default Streamlit header gap */
header[data-testid="stHeader"] {
    background: transparent;
    height: 0rem;
}

.block-container {
    padding-top: 1.2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}

/* Full app background */
.stApp {
    background: linear-gradient(135deg, #09090f 0%, #111827 35%, #312e81 100%);
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #020617 0%, #0f172a 100%);
    border-right: 1px solid rgba(255,255,255,0.12);
}

section[data-testid="stSidebar"] * {
    color: #f8fafc !important;
}

/* Sidebar spacing */
section[data-testid="stSidebar"] .block-container {
    padding-top: 2rem;
}

/* Main title */
.main-title {
    text-align: center;
    font-size: 50px;
    font-weight: 900;
    color: #c4b5fd;
    margin-top: 0px;
    margin-bottom: 8px;
}

.sub-title {
    text-align: center;
    font-size: 18px;
    color: #ddd6fe;
    margin-bottom: 30px;
}

/* Glass panel */
.glass-panel {
    background: rgba(255,255,255,0.08);
    border: 1px solid rgba(255,255,255,0.16);
    border-radius: 20px;
    padding: 24px;
    margin-bottom: 22px;
    box-shadow: 0px 12px 35px rgba(0,0,0,0.28);
}

/* Info box */
.info-box {
    background: rgba(124,58,237,0.20);
    border: 1px solid rgba(196,181,253,0.35);
    border-radius: 16px;
    padding: 18px 22px;
    color: #f5f3ff;
    font-size: 17px;
    margin-top: 12px;
}

/* Section titles */
.section-title {
    font-size: 28px;
    font-weight: 900;
    color: #ffffff;
    margin-top: 20px;
    margin-bottom: 12px;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: rgba(255,255,255,0.10);
    border: 1px solid rgba(255,255,255,0.20);
    border-radius: 18px;
    padding: 18px;
    margin-bottom: 10px;
}

[data-testid="stFileUploader"] label {
    color: #ffffff !important;
    font-size: 17px !important;
    font-weight: 800 !important;
}

[data-testid="stFileUploader"] section {
    background: #f8fafc !important;
    border-radius: 14px !important;
    border: none !important;
}

[data-testid="stFileUploader"] section * {
    color: #111827 !important;
}

[data-testid="stFileUploader"] button {
    background: linear-gradient(135deg, #7c3aed, #ec4899) !important;
    color: white !important;
    border-radius: 12px !important;
    border: none !important;
    font-weight: 800 !important;
}

/* Text area */
textarea {
    background-color: #0f172a !important;
    color: #ffffff !important;
    border: 2px solid #a78bfa !important;
    border-radius: 16px !important;
    font-size: 17px !important;
}

textarea::placeholder {
    color: transparent !important;
}

/* Button */
.stButton > button {
    background: linear-gradient(135deg, #7c3aed, #ec4899);
    color: white !important;
    font-size: 18px;
    font-weight: 900;
    border-radius: 16px;
    padding: 0.9rem 1rem;
    border: none;
    box-shadow: 0px 10px 25px rgba(236,72,153,0.30);
    transition: 0.25s;
}

.stButton > button:hover {
    background: linear-gradient(135deg, #9333ea, #f472b6);
    transform: translateY(-2px);
}

/* Metrics */
[data-testid="stMetric"] {
    background: rgba(255,255,255,0.10);
    padding: 18px;
    border-radius: 18px;
    border: 1px solid rgba(255,255,255,0.18);
}

[data-testid="stMetric"] * {
    color: #ffffff !important;
}

/* Answer */
.answer-box {
    background: rgba(16,185,129,0.18);
    border: 1px solid rgba(16,185,129,0.45);
    border-left: 8px solid #10b981;
    border-radius: 18px;
    padding: 26px;
    color: #ecfdf5;
    font-size: 18px;
    line-height: 1.8;
    margin-top: 12px;
}

/* Expander */
.streamlit-expanderHeader {
    background: #f8fafc !important;
    color: #111827 !important;
    border-radius: 12px !important;
}

.streamlit-expanderContent {
    background: rgba(255,255,255,0.08) !important;
    color: #f8fafc !important;
}

/* Alerts */
.stAlert {
    border-radius: 16px;
}

/* Checkbox */
.stCheckbox label span {
    color: #ffffff !important;
}

/* General text */
h1, h2, h3, h4, h5, h6, p, label {
    color: #f8fafc !important;
}

</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------
st.markdown("<div class='main-title'>📄 AI PDF Q&A Assistant</div>", unsafe_allow_html=True)
st.markdown(
    "<div class='sub-title'>Upload any PDF and ask simple, complex, or advanced questions</div>",
    unsafe_allow_html=True
)

# ---------------- SIDEBAR ----------------
with st.sidebar:
    st.markdown("## 📌 AI PDF Assistant")
    st.markdown("### ✨ Features")
    st.write("✅ Large PDF support")
    st.write("✅ Kaggle PDF support")
    st.write("✅ Complex question support")
    st.write("✅ FAISS search")
    st.write("✅ Reranking for accuracy")
    st.write("✅ Optional OCR")

    st.markdown("---")

    use_ocr = st.checkbox("Use OCR for scanned PDFs", value=False)

    st.markdown("---")
    st.write("🚀 Personal AI Project")

# Fixed model for stable UI
model_choice = "Fast - flan-t5-base"

# ---------------- UPLOAD ----------------
uploaded_pdf = st.file_uploader("📤 Upload your PDF", type=["pdf"])

# ---------------- LOAD MODELS ----------------
@st.cache_resource(show_spinner=False)
def load_models(model_choice):
    embed_model = SentenceTransformer("all-MiniLM-L6-v2")
    reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    if "large" in model_choice.lower() or "better" in model_choice.lower():
        model_name = "google/flan-t5-large"
    else:
        model_name = "google/flan-t5-base"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    answer_model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    return embed_model, reranker, tokenizer, answer_model

# ---------------- PDF TEXT EXTRACTION ----------------
def extract_pdf_text(uploaded_file, use_ocr=False):
    text = ""
    pdf = fitz.open(stream=uploaded_file.read(), filetype="pdf")

    for page_no, page in enumerate(pdf, start=1):
        page_text = page.get_text("text")

        if page_text and page_text.strip():
            text += f"\n[Page {page_no}]\n{page_text}\n"

        elif use_ocr and OCR_AVAILABLE:
            pix = page.get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            ocr_text = pytesseract.image_to_string(img)

            if ocr_text.strip():
                text += f"\n[Page {page_no} OCR]\n{ocr_text}\n"

    return text

# ---------------- CLEAN TEXT ----------------
def clean_text(text):
    text = text.replace("\x00", " ")
    text = text.replace("￾", "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# ---------------- CHUNKING ----------------
def split_text(text, chunk_size=220, overlap=55):
    words = text.split()
    chunks = []
    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])

        if len(chunk) > 80:
            chunks.append(chunk)

        start = end - overlap

    return chunks

# ---------------- CREATE FAISS INDEX ----------------
def create_index(chunks, embed_model, batch_size=32):
    embeddings_all = []

    progress = st.progress(0)
    total = (len(chunks) + batch_size - 1) // batch_size

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]

        emb = embed_model.encode(
            batch,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        embeddings_all.append(emb)
        progress.progress(min((i // batch_size + 1) / total, 1.0))

    progress.empty()

    embeddings = np.vstack(embeddings_all).astype("float32")
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings)

    return index

# ---------------- KEYWORD SCORE ----------------
def keyword_score(question, chunk):
    stopwords = {
        "what", "is", "are", "the", "a", "an", "of", "in", "on", "for",
        "to", "and", "or", "with", "by", "from", "how", "why", "explain",
        "describe", "discuss", "difference", "between"
    }

    q_words = set(re.findall(r"\w+", question.lower())) - stopwords
    c_words = set(re.findall(r"\w+", chunk.lower()))

    if not q_words:
        return 0

    return len(q_words.intersection(c_words))

# ---------------- RETRIEVE BEST CHUNKS ----------------
def retrieve_chunks(question, chunks, index, embed_model, reranker, first_k=45, final_k=5):
    q_emb = embed_model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    _, indices = index.search(q_emb, min(first_k, len(chunks)))

    candidates = []
    seen = set()

    for idx in indices[0]:
        if 0 <= idx < len(chunks):
            chunk = chunks[idx]

            if chunk not in seen:
                seen.add(chunk)
                candidates.append(chunk)

    if not candidates:
        return [], 0

    pairs = [[question, chunk] for chunk in candidates]
    rerank_scores = reranker.predict(pairs)

    scored = []

    for chunk, r_score in zip(candidates, rerank_scores):
        k_score = keyword_score(question, chunk)
        final_score = float(r_score) + (k_score * 2.5)
        scored.append((chunk, final_score, k_score))

    scored.sort(key=lambda x: x[1], reverse=True)

    best_chunks = [x[0] for x in scored[:final_k]]
    best_keyword_score = scored[0][2] if scored else 0

    return best_chunks, best_keyword_score

# ---------------- QUESTION TYPE ----------------
def detect_question_type(question):
    q = question.lower()

    if any(x in q for x in ["difference", "differentiate", "compare", "vs", "versus"]):
        return "comparison"
    if any(x in q for x in ["summary", "summarize", "overview", "main idea"]):
        return "summary"
    if any(x in q for x in ["advantages", "benefits", "merits"]):
        return "advantages"
    if any(x in q for x in ["disadvantages", "limitations", "problems", "demerits"]):
        return "disadvantages"
    if any(x in q for x in ["steps", "algorithm", "procedure", "process"]):
        return "steps"
    if any(x in q for x in ["why", "reason", "cause", "impact", "effect"]):
        return "reasoning"
    if any(x in q for x in ["example", "application", "uses"]):
        return "examples"
    if any(x in q for x in ["explain", "describe", "define", "what is"]):
        return "explanation"

    return "general"

# ---------------- PROMPT ----------------
def build_prompt(question, context):
    q_type = detect_question_type(question)

    if q_type == "comparison":
        style = "Answer as a simple comparison using bullet points."
    elif q_type == "summary":
        style = "Give a short summary in 5 to 7 simple points."
    elif q_type == "advantages":
        style = "List advantages in bullet points."
    elif q_type == "disadvantages":
        style = "List disadvantages or limitations in bullet points."
    elif q_type == "steps":
        style = "Give step-by-step answer using numbering."
    elif q_type == "reasoning":
        style = "Give reasons clearly using simple cause-and-effect explanation."
    elif q_type == "examples":
        style = "Give simple examples or applications from the PDF."
    elif q_type == "explanation":
        style = "Explain clearly in simple points."
    else:
        style = "Give a direct and simple answer."

    prompt = f"""
You are an AI PDF question answering assistant.

Use ONLY the given PDF content.

Rules:
1. Answer only from the PDF content.
2. Do not use outside knowledge.
3. Do not repeat sentences.
4. Do not copy long paragraphs.
5. Give simple and clean answers.
6. If the context is not related to the question, say: Relevant information not found in the PDF.
7. If the answer is not available, say: Answer not found in the uploaded PDF.
8. For advanced questions, combine relevant points from the context and explain simply.

Answer style:
{style}

PDF Content:
{context}

Question:
{question}

Final Answer:
"""

    return prompt

# ---------------- GENERATE ANSWER ----------------
def generate_answer(question, context, tokenizer, model):
    prompt = build_prompt(question, context)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=420,
            num_beams=5,
            no_repeat_ngram_size=3,
            repetition_penalty=1.5,
            early_stopping=True
        )

    answer = tokenizer.decode(output[0], skip_special_tokens=True)
    return clean_answer(answer)

# ---------------- CLEAN ANSWER ----------------
def clean_answer(answer):
    answer = answer.strip()
    answer = re.sub(r"\s+", " ", answer)

    remove_terms = [
        "Final Answer:",
        "Answer:",
        "PDF Content:",
        "Question:"
    ]

    for term in remove_terms:
        answer = answer.replace(term, "")

    answer = answer.strip()

    if not answer:
        return "Answer not found in the uploaded PDF."

    answer = answer.replace(". ", ".<br><br>")
    answer = answer.replace("- ", "<br>• ")

    return answer

# ---------------- MAIN APP ----------------
if uploaded_pdf is None:
    st.markdown(
        "<div class='info-box'>📌 Upload a PDF to start asking questions.</div>",
        unsafe_allow_html=True
    )

else:
    if use_ocr and not OCR_AVAILABLE:
        st.warning("OCR package is not installed. Install pytesseract and pillow, or keep OCR unchecked.")

    with st.spinner("Loading AI models for first time..."):
        embed_model, reranker, tokenizer, answer_model = load_models(model_choice)

    with st.spinner("Reading PDF..."):
        raw_text = extract_pdf_text(uploaded_pdf, use_ocr)
        pdf_text = clean_text(raw_text)

    if len(pdf_text) < 100:
        st.error("This PDF has very little readable text. It may be scanned. Try enabling OCR.")
        st.stop()

    words = len(pdf_text.split())

    st.success("✅ AI models loaded and PDF processed")

    col1, col2, col3 = st.columns(3)
    col1.metric("📄 File", uploaded_pdf.name)
    col2.metric("📝 Words", words)
    col3.metric("✅ Status", "Ready")

    if words > 50000:
        st.warning("Large PDF detected. Processing may take time.")

    with st.spinner("Creating searchable chunks..."):
        chunks = split_text(pdf_text)

    with st.spinner("Building search index..."):
        index = create_index(chunks, embed_model)

    st.success(f"✅ PDF is ready for questions. Created {len(chunks)} chunks.")

    st.markdown("<div class='section-title'>💬 Ask Your Question</div>", unsafe_allow_html=True)

    question = st.text_area(
        "Type your question here:",
        placeholder="",
        height=130,
        label_visibility="collapsed"
    )

    ask = st.button("🚀 Get Answer", use_container_width=True)

    if ask:
        if not question.strip():
            st.warning("Please type a question first.")
        else:
            with st.spinner("Finding the best answer..."):
                relevant_chunks, best_keyword_score = retrieve_chunks(
                    question,
                    chunks,
                    index,
                    embed_model,
                    reranker,
                    first_k=45,
                    final_k=5
                )

                if not relevant_chunks:
                    st.error("No relevant content found in the PDF.")
                    st.stop()

                context = " ".join(relevant_chunks[:4])

                answer = generate_answer(
                    question,
                    context,
                    tokenizer,
                    answer_model
                )

            st.markdown("<div class='section-title'>🧠 Answer</div>", unsafe_allow_html=True)
            st.markdown(
                f"<div class='answer-box'>{answer}</div>",
                unsafe_allow_html=True
            )

            with st.expander("📄 Relevant PDF Content Used"):
                for i, chunk in enumerate(relevant_chunks, 1):
                    st.markdown(f"**Content {i}:**")
                    st.write(chunk[:900])
                    st.markdown("---")
