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


# Add here:
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"


# Audio → text
import whisper

# Embeddings & vector store
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# Offline LLM (example with HF transformers)
from transformers import AutoTokenizer, AutoModelForCausalLM


# CONFIG 
EMBED_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
RAG_LLM_MODEL_NAME = "gpt2"      # replace with your preferred local model

DATA_DIR = "data"                # folder containing your documents
INDEX_PATH = "vector_index.faiss"
META_PATH = "metadata.json"

# MODELS 
print("Loading embedding model...")
embed_model = SentenceTransformer(EMBED_MODEL_NAME)
VECTOR_DIM = embed_model.get_sentence_embedding_dimension()

print("Loading LLM (this may take a while the first time)...")
tokenizer = AutoTokenizer.from_pretrained(RAG_LLM_MODEL_NAME)
llm_model = AutoModelForCausalLM.from_pretrained(RAG_LLM_MODEL_NAME)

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
    chunk_size: int = 800,   # approx words; adjust as needed
    chunk_overlap: int = 200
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
            print(f"⚠️ Failed to load existing index ({e}). Rebuilding a fresh one...")
            # remove bad files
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
        print("Creating new FAISS index...")
        index = faiss.IndexFlatL2(VECTOR_DIM)
        chunk_metadata = {}



def embed_chunks_and_add_to_index(chunks: List[Dict[str, Any]]):
    """
    Compute embeddings for chunks and add them to FAISS + metadata.
    """
    global index, chunk_metadata

    if not chunks:
        return

    texts = [c["text"] for c in chunks]
    vectors = embed_model.encode(texts, convert_to_numpy=True)
    vectors = np.array(vectors).astype("float32")

    # current size before adding
    start_id = len(chunk_metadata)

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


# 5. RETRIEVAL 

def retrieve_relevant_chunks(question: str, k: int = 5) -> List[Dict[str, Any]]:
    """
    Given a user question, return top-k relevant chunks.
    """
    if index is None or len(chunk_metadata) == 0:
        raise RuntimeError("Index is empty. Ingest documents first.")

    q_vec = embed_model.encode([question], convert_to_numpy=True)
    q_vec = np.array(q_vec).astype("float32")

    D, I = index.search(q_vec, k)
    indices = I[0]

    results = []
    for idx in indices:
        key = str(int(idx))
        meta = chunk_metadata.get(key)
        if meta:
            results.append(meta)

    return results


def build_context(chunks: List[Dict[str, Any]]) -> str:
    """
    Merge retrieved chunks into a context string for the LLM.
    """
    parts = []
    for c in chunks:
        header = f"[Source: {c.get('source_path', '')}, DocID: {c['doc_id']}]"
        parts.append(header + "\n" + c["text"])
    return "\n\n".join(parts)


# 6. RAG ANSWER GENERATION

RAG_PROMPT_TEMPLATE = """
You are an offline question answering assistant.
Use ONLY the information provided in the CONTEXT to answer the QUESTION.
If the answer is not present in the context, say:
"I don't know from the documents."

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
""".strip()


def generate_answer(question: str, context: str, max_new_tokens: int = 150) -> str:
    """
    Use a local LLM (transformers model) to generate an answer from context,
    making sure we don't exceed the model's max position embeddings.
    """
    prompt = RAG_PROMPT_TEMPLATE.format(context=context, question=question)

    # 1) Tokenize prompt
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,              # cut the prompt if it’s too long
        max_length=llm_model.config.n_positions  # e.g. 1024 for gpt2
    )

    input_len = inputs["input_ids"].shape[1]
    max_positions = llm_model.config.n_positions  # usually 1024 for gpt2

    # 2) Compute how many new tokens we are allowed to generate
    allowed_new_tokens = max_positions - input_len
    if allowed_new_tokens <= 0:
        # prompt itself is too long → hard truncate from the left
        inputs["input_ids"] = inputs["input_ids"][:, - (max_positions - 50):]
        if "attention_mask" in inputs:
            inputs["attention_mask"] = inputs["attention_mask"][:, - (max_positions - 50):]
        allowed_new_tokens = 50  # small but safe

    # don't exceed user-requested max_new_tokens
    allowed_new_tokens = min(max_new_tokens, allowed_new_tokens)

    output_ids = llm_model.generate(
        **inputs,
        max_new_tokens=allowed_new_tokens,
        do_sample=True,
        top_p=0.9,
        temperature=0.7,
        pad_token_id=tokenizer.eos_token_id,
    )

    full_text = tokenizer.decode(output_ids[0], skip_special_tokens=True)
    if full_text.startswith(prompt):
        answer = full_text[len(prompt):].strip()
    else:
        answer = full_text.strip()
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
    # 1. Build/load index
    build_or_load_index()

    # 2. First-time: ingest documents in DATA_DIR
    if len(chunk_metadata) == 0:
        print(f"No existing index. Ingesting documents from: {DATA_DIR}")
        ingest_folder(DATA_DIR)
    else:
        print("Index already has data. Skipping ingestion step. "
              "Delete vector_index.faiss & metadata.json to rebuild from scratch.")

    # 3. Interactive Q&A
    print("\n=== Multimodal Offline RAG System ===")
    print("Ask questions about your local documents.")
    print("Type 'exit' to quit.\n")

    while True:
        question = input("Question: ").strip()
        if question.lower() in {"exit", "quit"}:
            break

        retrieved_chunks = retrieve_relevant_chunks(question, k=3)
        context = build_context(retrieved_chunks)
        answer = generate_answer(question, context)

        print("\nAnswer:")
        print(answer)
        print("\nSources used:")
        for c in retrieved_chunks:
            print(f" - {c.get('source_path', '')} (DocID: {c['doc_id']})")
        print("\n" + "="*60 + "\n")
