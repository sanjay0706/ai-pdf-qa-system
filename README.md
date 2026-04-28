# 📄 AI PDF Question Answering System

An AI-powered web application that allows users to upload PDF files and ask questions based on the PDF content.

## 🚀 Features

- Upload any PDF
- Ask simple and advanced questions
- Supports large PDFs
- Works with Kaggle PDFs and research documents
- Uses FAISS for fast document search
- Uses Sentence Transformers for semantic understanding
- Uses Hugging Face Transformer model for answer generation
- Provides clean and simple answers
- Optional OCR support for scanned PDFs

## 🧠 How It Works

1. User uploads a PDF
2. Text is extracted from the PDF
3. Text is split into smaller chunks
4. Chunks are converted into embeddings
5. FAISS searches the most relevant chunks
6. AI model generates an answer from the selected content

## 🛠️ Tech Stack

- Python
- Streamlit
- PyMuPDF
- FAISS
- Sentence Transformers
- Hugging Face Transformers
- PyTorch

## ▶️ How to Run

```bash
pip install -r requirements.txt
streamlit run app.py