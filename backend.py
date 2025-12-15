import os
import uuid
import json
import re
import shutil
from typing import List, Dict, Any

# Document handling
import pdfplumber
import docx
from PIL import Image
import pytesseract
import whisper

# Embeddings & vector store
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Offline LLM
from transformers import AutoTokenizer, AutoModelForCausalLM

# --- CONFIGURATION ---
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RAG_LLM_MODEL_NAME = "gpt2" # Or "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

BASE_DATA_DIR = "data_sessions" # New root folder for sessions

# --- GLOBAL STATE ---
class RAGSystem:
    def __init__(self):
        self.embed_model = None
        self.tokenizer = None
        self.llm_model = None
        
        # Current active session state
        self.active_session_id = None
        self.index = None
        self.chunk_metadata = {}
        self.vector_dim = 0

rag_system = RAGSystem()

# --- 1. INITIALIZATION ---
def initialize_models():
    """Load heavy AI models once."""
    if rag_system.embed_model is None:
        print("Loading embedding model...")
        rag_system.embed_model = SentenceTransformer(EMBED_MODEL_NAME)
        rag_system.vector_dim = rag_system.embed_model.get_sentence_embedding_dimension()

    if rag_system.llm_model is None:
        print("Loading LLM...")
        rag_system.tokenizer = AutoTokenizer.from_pretrained(RAG_LLM_MODEL_NAME)
        rag_system.llm_model = AutoModelForCausalLM.from_pretrained(RAG_LLM_MODEL_NAME)
        if rag_system.tokenizer.pad_token is None:
            rag_system.tokenizer.pad_token = rag_system.tokenizer.eos_token

def get_session_paths(session_id):
    """Return paths for a specific session."""
    session_folder = os.path.join(BASE_DATA_DIR, session_id)
    files_folder = os.path.join(session_folder, "files")
    index_path = os.path.join(session_folder, "vector_index.faiss")
    meta_path = os.path.join(session_folder, "metadata.json")
    history_path = os.path.join(session_folder, "chat_history.json")
    
    if not os.path.exists(files_folder):
        os.makedirs(files_folder)
        
    return session_folder, files_folder, index_path, meta_path, history_path

def load_session_index(session_id):
    """Switch the active memory to the selected session."""
    if rag_system.active_session_id == session_id and rag_system.index is not None:
        return # Already loaded
    
    _, _, index_path, meta_path, _ = get_session_paths(session_id)
    
    if os.path.exists(index_path) and os.path.exists(meta_path):
        try:
            rag_system.index = faiss.read_index(index_path)
            with open(meta_path, "r", encoding="utf-8") as f:
                rag_system.chunk_metadata = json.load(f)
        except:
            rag_system.index = faiss.IndexFlatL2(rag_system.vector_dim)
            rag_system.chunk_metadata = {}
    else:
        rag_system.index = faiss.IndexFlatL2(rag_system.vector_dim)
        rag_system.chunk_metadata = {}
        
    rag_system.active_session_id = session_id

# --- 2. EXTRACTION HELPERS (Same as before) ---
def extract_text_from_pdf(path):
    text = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            text.append(page.extract_text() or "")
    return "\n".join(text)

def extract_text_from_docx(path):
    doc = docx.Document(path)
    return "\n".join(p.text for p in doc.paragraphs)

def extract_text_from_image(path):
    try:
        img = Image.open(path)
        return pytesseract.image_to_string(img)
    except: return ""

def extract_text_from_audio(path):
    try:
        model = whisper.load_model("base")
        result = model.transcribe(path)
        return result["text"]
    except: return ""

def ingest_file(file_obj, filename, session_id):
    """Save file to session folder and extract text."""
    _, files_folder, _, _, _ = get_session_paths(session_id)
    file_path = os.path.join(files_folder, filename)
    
    # Save the file
    with open(file_path, "wb") as f:
        f.write(file_obj.getbuffer())

    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf": text = extract_text_from_pdf(file_path)
    elif ext in [".docx", ".doc"]: text = extract_text_from_docx(file_path)
    elif ext in [".png", ".jpg", ".jpeg"]: text = extract_text_from_image(file_path)
    elif ext in [".wav", ".mp3"]: text = extract_text_from_audio(file_path)
    else: return None

    return {
        "doc_id": str(uuid.uuid4()),
        "source_type": ext,
        "source_path": filename,
        "text": text
    }

# --- 3. PROCESSING ---
def clean_text(text):
    text = text.replace("\xa0", " ")
    return re.sub(r"\s+", " ", text).strip()

def chunk_text(doc, chunk_size=500, chunk_overlap=100):
    text = clean_text(doc["text"])
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_str = " ".join(words[start:end])
        chunks.append({
            "chunk_id": str(uuid.uuid4()),
            "doc_id": doc["doc_id"],
            "text": chunk_str,
            "metadata": {"source_path": doc["source_path"]}
        })
        if end == len(words): break
        start = end - chunk_overlap
    return chunks

def add_chunks_to_session_index(chunks, session_id):
    if not chunks: return
    
    # Ensure we are working on the right index
    load_session_index(session_id)
    
    texts = [c["text"] for c in chunks]
    vectors = rag_system.embed_model.encode(texts, convert_to_numpy=True)
    
    start_id = len(rag_system.chunk_metadata)
    rag_system.index.add(vectors.astype("float32"))
    
    for i, chunk in enumerate(chunks):
        rag_system.chunk_metadata[str(start_id + i)] = chunk
        
    # Save to session specific path
    _, _, index_path, meta_path, _ = get_session_paths(session_id)
    faiss.write_index(rag_system.index, index_path)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(rag_system.chunk_metadata, f, indent=2)

# --- 4. RETRIEVAL ---
def retrieve(question, session_id, k=3):
    load_session_index(session_id) # Switch memory first!
    
    if rag_system.index is None or rag_system.index.ntotal == 0:
        return []
        
    q_vec = rag_system.embed_model.encode([question], convert_to_numpy=True)
    D, I = rag_system.index.search(q_vec.astype("float32"), k)
    
    results = []
    for idx in I[0]:
        if idx != -1:
            key = str(int(idx))
            if key in rag_system.chunk_metadata:
                results.append(rag_system.chunk_metadata[key])
    return results

def generate_answer(question, context, max_new_tokens=150):
    prompt = f"CONTEXT:\n{context}\n\nQUESTION:\n{question}\n\nANSWER:"
    max_capacity = rag_system.llm_model.config.n_positions
    safe_input_limit = max_capacity - max_new_tokens
    
    inputs = rag_system.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=safe_input_limit)
    
    output = rag_system.llm_model.generate(
        **inputs, 
        max_new_tokens=max_new_tokens,
        pad_token_id=rag_system.tokenizer.eos_token_id,
        do_sample=True,
        temperature=0.7
    )
    full_text = rag_system.tokenizer.decode(output[0], skip_special_tokens=True)
    if "ANSWER:" in full_text: return full_text.split("ANSWER:")[-1].strip()
    return full_text.strip()