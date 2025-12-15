# 1. IMPORTS & GLOBALS
import os
import uuid
import json
import re
from typing import List, Dict, Any

# Document handling
import pdfplumber
import docx

# Images & OCR
from PIL import Image
import pytesseract


pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# Audio → text
import whisper

# Embeddings & vector store
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import torch

# Offline LLM (example with HF transformers)
from transformers import AutoTokenizer, AutoModelForCausalLM


# CONFIG 
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RAG_LLM_MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"      # replace with your preferred local model

DATA_DIR = "data"                # folder containing your documents
INDEX_PATH = "vector_index.faiss"
META_PATH = "metadata.json"

# MODELS 
print("Loading embedding model...")
embed_model = SentenceTransformer(EMBED_MODEL_NAME)
VECTOR_DIM = embed_model.get_sentence_embedding_dimension()

print("Loading LLM (this may take a while the first time)...")
tokenizer = AutoTokenizer.from_pretrained(
    RAG_LLM_MODEL_NAME,
    trust_remote_code=True
)

llm_model = AutoModelForCausalLM.from_pretrained(
    RAG_LLM_MODEL_NAME,
    device_map="cpu",
    torch_dtype="auto",
    trust_remote_code=True
)

llm_model.eval()  # evaluation mode

# ensure pad token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# in-memory metadata: faiss_id (str) -> metadata dict
chunk_metadata: Dict[str, Dict[str, Any]] = {}

# FAISS index will be initialized later
index = None


#2. INGESTION (MULTIMODAL) 
def extract_text_from_pdf(path: str) -> str:
    text = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            text.append(page_text)
    return "\n".join(text)


def extract_text_from_docx(path: str) -> str:
    doc = docx.Document(path)
    return "\n".join(p.text for p in doc.paragraphs)


def extract_text_from_image(path: str) -> str:
    img = Image.open(path)
    text = pytesseract.image_to_string(img)
    return text


def extract_text_from_audio(path: str) -> str:
    # You can change model size: tiny, base, small, medium, large
    w_model = whisper.load_model("base")
    result = w_model.transcribe(path)
    return result["text"]


def ingest_file(path: str) -> Dict[str, Any]:
    """
    Detect file type, extract text, return a unified doc dict.
    """
    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        text = extract_text_from_pdf(path)
        source_type = "pdf"
    elif ext in [".docx", ".doc"]:
        text = extract_text_from_docx(path)
        source_type = "docx"
    elif ext in [".png", ".jpg", ".jpeg"]:
        text = extract_text_from_image(path)
        source_type = "image"
    elif ext in [".wav", ".mp3", ".m4a"]:
        text = extract_text_from_audio(path)
        source_type = "audio"
    else:
        raise ValueError(f"Unsupported file type: {ext} for file {path}")

    return {
        "doc_id": str(uuid.uuid4()),
        "source_type": source_type,
        "source_path": path,
        "text": text
    }


# 3. CLEANING & CHUNKING 

def clean_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def chunk_text(
    doc: Dict[str, Any],
    chunk_size: int = 250,   # smaller chunks = more focused retrieval
    chunk_overlap: int = 50
) -> List[Dict[str, Any]]:
    """
    Break doc text into overlapping chunks.
    """
    text = clean_text(doc["text"])
    words = text.split()

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunk_words = words[start:end]
        chunk_str = " ".join(chunk_words)

        chunk_id = str(uuid.uuid4())
        chunks.append({
            "chunk_id": chunk_id,
            "doc_id": doc["doc_id"],
            "text": chunk_str,
            "metadata": {
                "source_type": doc["source_type"],
                "source_path": doc["source_path"],
            }
        })

        if end == len(words):
            break
        start = end - chunk_overlap

    return chunks


# 4. INDEX BUILD / LOAD 

def build_or_load_index():
    """
    Initialize FAISS index and metadata, or load existing files.
    If loading fails (corrupted .faiss), rebuild a fresh index.
    """
    global index, chunk_metadata

    if os.path.exists(INDEX_PATH) and os.path.exists(META_PATH):
        print("Loading existing index and metadata...")
        try:
            index = faiss.read_index(INDEX_PATH)
            with open(META_PATH, "r", encoding="utf-8") as f:
                chunk_metadata = json.load(f)
        except Exception as e:
            
            # corrupted files -> recreate
            try:
                os.remove(INDEX_PATH)
            except OSError:
                pass
            try:
                os.remove(META_PATH)
            except OSError:
                pass

            index = faiss.IndexFlatL2(VECTOR_DIM)
            chunk_metadata = {}
    else:
        index = faiss.IndexFlatL2(VECTOR_DIM)
        chunk_metadata = {}



def embed_chunks_and_add_to_index(chunks: List[Dict[str, Any]]):
    global index, chunk_metadata
    if not chunks:
        return

    texts = [c["text"] for c in chunks]
    vectors = embed_model.encode(texts, convert_to_numpy=True)
    vectors = np.array(vectors).astype("float32")

    # ✅ Normalize vectors for cosine similarity
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    # avoid division by zero
    norms[norms == 0] = 1.0
    vectors /= norms

    # compute start id based on current index size BEFORE adding
    start_id = int(index.ntotal) if index is not None else 0

    index.add(vectors)


    for i, chunk in enumerate(chunks):
        faiss_id = start_id + i
        key = str(faiss_id)
        chunk_metadata[key] = {
            "chunk_id": chunk["chunk_id"],
            "doc_id": chunk["doc_id"],
            "text": chunk["text"],
            **chunk["metadata"]
        }

    # persist to disk
    faiss.write_index(index, INDEX_PATH)
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(chunk_metadata, f, ensure_ascii=False, indent=2)

# improved keyword-based filter (removes stopwords, short words)
_STOPWORDS = {
    "a","an","the","and","or","of","in","on","for","to","with","is","are","was","were",
    "be","by","this","that","these","those","it","as","at","from","which","what","when",
    "how","why","has","have","had","do","does","did","can","could","should","would",
    "i","you","we","they","he","she","them","his","her","their"
}

def filter_relevant_chunks(question: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Keep chunks only if they match AT LEAST TWO meaningful keywords.
    Prevents random context leakage.
    """
    q_words = [w.lower() for w in re.findall(r'\w+', question) if len(w) >= 3]
    keywords = [w for w in q_words if w not in _STOPWORDS]

    if len(keywords) < 2:
        return chunks  # don’t over-filter very short questions

    relevant = []
    for c in chunks:
        txt = c["text"].lower()
        match_count = 0
        for kw in keywords:
            if re.search(r'\b' + re.escape(kw) + r'\b', txt):
                match_count += 1
        if match_count >= 2:
            relevant.append(c)

    return relevant


# 5. RETRIEVAL 

def retrieve_relevant_chunks(question: str, k: int = 10, distance_threshold: float = 1.0):
    """
    Stricter retrieval to avoid unrelated context.
    """
    if index is None or len(chunk_metadata) == 0:
        return []

    q_vec = embed_model.encode([question], convert_to_numpy=True).astype("float32")
    q_vec /= max(np.linalg.norm(q_vec), 1e-6)

    D, I = index.search(q_vec, k)

    results = []
    for dist, idx in zip(D[0], I[0]):
        if idx < 0:
            continue
        if dist <= distance_threshold:
            meta = chunk_metadata.get(str(int(idx)))
            if meta:
                results.append(meta)

    return results


def is_descriptive_question(question: str) -> bool:
    keywords = [
        "explain", "describe", "how", "why", "advantages", "disadvantages",
        "benefits", "process", "working", "difference", "compare", "role"
    ]
    q = question.lower()
    return any(k in q for k in keywords)


# 6. RAG ANSWER GENERATION
def generate_answer(question: str, context_chunks: List[Dict[str, Any]]) -> str:
    if not context_chunks:
        return "I don't know"

    # ✅ USE ONLY THE TOP 1 CHUNK (CRITICAL FIX)
    context_text = context_chunks[0]["text"]

    # ✅ STRICT EXTRACTIVE PROMPT
    prompt = f"""
You must answer ONLY by copying information that already exists
word-for-word or near word-for-word from the context.

Rules:
- Do NOT explain
- Do NOT add new information
- Do NOT summarize
- Do NOT combine multiple ideas
- Use ONLY the context
- If a clear answer is not present, reply exactly: I don't know

CONTEXT:
{context_text}

QUESTION:
{question}

ANSWER:
""".strip()

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=4096
    )

    # ✅ SHORT ANSWERS ONLY
    max_tokens = 50 if is_definition_question(question) else 80

    with torch.no_grad():
        output = llm_model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=False,
            repetition_penalty=1.3,
            pad_token_id=tokenizer.eos_token_id
        )

    decoded = tokenizer.decode(output[0], skip_special_tokens=True)

    # Extract answer only
    answer = decoded.split("ANSWER:")[-1].strip()

    # ❌ Kill hallucinations / soft language
    banned_phrases = [
        "i think",
        "it seems",
        "based on",
        "generally",
        "in general",
        "however",
        "may be",
        "could be",
        "not enough information"
    ]

    if any(p in answer.lower() for p in banned_phrases):
        return "I don't know"

    # ✅ Final safety trim (2 lines max)
    answer = " ".join(answer.splitlines()[:2]).strip()

    if len(answer) < 5:
        return "I don't know"

    return answer


# 7. PIPELINE: BUILD INDEX FROM FOLDER

def ingest_folder(folder: str):
    """
    Walk through a folder and ingest all supported files.
    """
    supported_exts = {".pdf", ".docx", ".doc", ".png", ".jpg", ".jpeg", ".wav", ".mp3", ".m4a"}

    files = []
    for root, _, filenames in os.walk(folder):
        for name in filenames:
            ext = os.path.splitext(name)[1].lower()
            if ext in supported_exts:
                files.append(os.path.join(root, name))

    print(f"Found {len(files)} files to ingest.")

    for path in files:
        print(f"\nIngesting: {path}")
        try:
            doc = ingest_file(path)
            chunks = chunk_text(doc)
            print(f"  -> {len(chunks)} chunks")
            embed_chunks_and_add_to_index(chunks)
        except Exception as e:
            print(f"  !! Failed to ingest {path}: {e}")


# 8. MAIN INTERACTIVE LOOP 

if __name__ == "__main__":
    # Build/load index
    build_or_load_index()

    # Ingest documents only if index empty
    if len(chunk_metadata) == 0:
        print(f"Ingesting documents from: {DATA_DIR}")
        ingest_folder(DATA_DIR)
    else:
        print("Index already has data. Skipping ingestion.")

    print("\n=== Multimodal Offline RAG System ===")
    print("Ask questions about your local documents. Type 'exit' to quit.\n")

    while True:
        question = input("Question: ").strip()
        if question.lower() in {"exit", "quit"}:
            break

        # --- Retrieval ---
        retrieved_chunks = retrieve_relevant_chunks(question, k=10, distance_threshold=0.6)
        retrieved_chunks = filter_relevant_chunks(question, retrieved_chunks)

        # Relax retrieval if nothing found
        if not retrieved_chunks:
            retrieved_chunks = retrieve_relevant_chunks(question, k=20, distance_threshold=1.5)
            retrieved_chunks = filter_relevant_chunks(question, retrieved_chunks)

        if not retrieved_chunks:
            # minimal, direct reply — no debug info
            print("\nAnswer:")
            print("I don't know from the documents.\n")
            continue

        answer = generate_answer(question, retrieved_chunks)
        print("\nAnswer:")
        print(answer + "\n")

def is_definition_question(question: str) -> bool:
    q = question.lower().strip()
    return q.startswith("what is") or q.startswith("define")
