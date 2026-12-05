import os
import uuid
import json
import re
import shutil
import re
from typing import List, Dict, Any

# Document handling
import pdfplumber
import docx
from PIL import Image
import pytesseract
import whisper
import subprocess

# Embeddings & vector store
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Offline LLM
from transformers import AutoTokenizer, AutoModelForCausalLM

# --- CONFIGURATION ---
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RAG_LLM_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

BASE_DATA_DIR = "data_sessions" # New root folder for sessions

# --- GLOBAL STATE ---
class RAGSystem:
    def __init__(self):
        self.embed_model = None
        self.tokenizer = None
        self.llm_model = None
        self.whisper_model = None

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

    print("DEBUG - Embedding model:", rag_system.embed_model)
    if rag_system.whisper_model is None:
        print("Loading Whisper model...")
        rag_system.whisper_model = whisper.load_model("base")
    print("DEBUG - LLM model:", rag_system.llm_model)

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

def extract_text_from_video(path):
    try:
        import tempfile

        with tempfile.TemporaryDirectory() as temp_dir:

            # Extract audio from the video
            audio_path = os.path.join(temp_dir, "audio.wav")

            subprocess.run(
                [
                    "ffmpeg", "-i", path,
                    "-vn",
                    "-ac", "1",
                    "-ar", "16000",
                    "-y", audio_path
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

            # Transcribe extracted audio
            audio_text = extract_text_from_audio(audio_path)

            # Extract one frame every 30 seconds
            frames_dir = os.path.join(temp_dir, "frames")
            os.makedirs(frames_dir, exist_ok=True)

            subprocess.run(
                [
                    "ffmpeg", "-i", path,
                    "-vf", "fps=1/30",
                    os.path.join(frames_dir, "frame_%04d.jpg")
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL
            )

            # Extract text from video frames using OCR
            frame_texts = []

            for frame_name in sorted(os.listdir(frames_dir)):
                frame_path = os.path.join(frames_dir, frame_name)
                text = extract_text_from_image(frame_path)

                if text.strip():
                    frame_texts.append(text.strip())


            print("Video audio characters:", len(audio_text))
            print("Video frames extracted:", len(os.listdir(frames_dir)))
            print("Video OCR text:", sum(len(t) for t in frame_texts))

            # Combine audio transcription and frame text
            return (
                "Audio Transcript:\n"
                + audio_text
                + "\n\nVisible Text in Video:\n"
                + "\n".join(frame_texts)
            )

    except Exception as e:
        print("Video extraction error:", e)
        return ""

def extract_text_from_audio(path):
    try:
        result = rag_system.whisper_model.transcribe(path)
        return result["text"]
    except Exception as e:
        print("Audio transcription error:", e)
        return ""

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
    elif ext in [".mp4", ".avi", ".mov", ".mkv", ".webm"]: text = extract_text_from_video(file_path)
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
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text.strip()

def chunk_text(doc, chunk_size=120, chunk_overlap=20):
    text = clean_text(doc["text"])

    # Split document while preserving section headings and line breaks
    lines = text.split("\n")

    chunks = []
    current_chunk = []
    current_word_count = 0

    for line in lines:
        line = line.strip()

        if not line:
            continue

        line_word_count = len(line.split())

        # Start a new chunk if adding this line exceeds the limit
        if current_word_count + line_word_count > chunk_size and current_chunk:

            chunk_str = "\n".join(current_chunk)

            chunks.append({
                "chunk_id": str(uuid.uuid4()),
                "doc_id": doc["doc_id"],
                "text": chunk_str,
                "metadata": {"source_path": doc["source_path"]}
            })

            current_chunk = []
            current_word_count = 0

        current_chunk.append(line)
        current_word_count += line_word_count

    # Store the remaining content
    if current_chunk:
        chunks.append({
            "chunk_id": str(uuid.uuid4()),
            "doc_id": doc["doc_id"],
            "text": "\n".join(current_chunk),
            "metadata": {"source_path": doc["source_path"]}
        })

    print("Total words:", len(text.split()))
    print("Total chunks:", len(chunks))

    for i, chunk in enumerate(chunks):  
        print(f"\nChunk {i + 1} word count:", len(chunk["text"].split()))
        print(chunk["text"][:200])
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
    messages = [
        {
            "role": "system",
            "content": (
                "You are a precise document question-answering assistant. "
                "Answer only using facts explicitly supported by the provided context. "
                "Identify the exact passage that supports the answer before responding. "
                "Use surrounding headings, labels, and sentences to interpret dates, "
                "numbers, names, and other information correctly. "
                "Never treat an unrelated number or date as the answer to a question. "
                "If the context does not contain sufficient evidence, respond exactly: "
                "Information not available in the provided document. "
                "Never guess, infer unsupported facts, or fabricate information."
            )
        },
        {
            "role": "user",
            "content": (
                f"CONTEXT:\n{context}\n\n"
                f"QUESTION:\n{question}\n\n"
                "Return your response in this exact format:\n"
                "ANSWER: <your answer>\n"
                "EVIDENCE: <exact supporting passage copied from the context>\n\n"
                "If the answer is unavailable, use:\n"
                "ANSWER: Information not available in the provided document.\n"
                "EVIDENCE: NONE\n\n"
                "Do not create or modify evidence. Copy it exactly from the context."
            )
        }
    ]

    # Create model prompt
    prompt = rag_system.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    # Calculate safe input length
    max_capacity = getattr(
        rag_system.llm_model.config,
        "max_position_embeddings",
        getattr(rag_system.llm_model.config, "n_positions", 2048)
    )

    safe_input_limit = max(1, max_capacity - max_new_tokens)

    inputs = rag_system.tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=safe_input_limit
    )

    # Generate answer
    output = rag_system.llm_model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        pad_token_id=rag_system.tokenizer.eos_token_id,
        do_sample=False
    )

    # Decode generated tokens only
    generated_tokens = output[0][inputs["input_ids"].shape[-1]:]

    answer = rag_system.tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )

    print("\n========== RAW MODEL OUTPUT ==========")
    print(answer)
    print("========== END RAW OUTPUT ==========\n")

    answer = answer.strip()

    # Validate response format
    if "ANSWER:" not in answer or "EVIDENCE:" not in answer:
        return "Information not available in the provided document."

    answer_part = answer.split("ANSWER:", 1)[1]
    answer_text, evidence_part = answer_part.split("EVIDENCE:", 1)

    answer_text = answer_text.strip()
    evidence_text = evidence_part.strip()
    # Extract exact quoted evidence when the model adds an explanation
    quoted_evidence = re.search(r'"([^"]+)"', evidence_text)
    if quoted_evidence:
        evidence_text = quoted_evidence.group(1).strip()

    # Reject empty answers
    if not answer_text:
        return "Information not available in the provided document."

    # Reject unavailable evidence
    if not evidence_text or evidence_text.upper() == "NONE":
        return "Information not available in the provided document."

    # Evidence must exist exactly in retrieved context
    if evidence_text not in context:
        return "Information not available in the provided document."

    # Basic lexical validation
    answer_words = set(
        re.findall(r"\b\w+\b", answer_text.lower())
    )

    evidence_words = set(
        re.findall(r"\b\w+\b", evidence_text.lower())
    )

    important_words = {
        word for word in answer_words
        if len(word) > 2
        and word not in {
            "the", "and", "for", "with", "from",
            "this", "that", "was", "are", "has",
            "have", "not", "years", "year"
        }
    }

    # Reject answers containing unsupported keywords
    if not important_words.issubset(evidence_words):
        return "Information not available in the provided document."

    return answer_text
