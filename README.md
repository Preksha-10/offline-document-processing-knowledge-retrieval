# Offline Document Processing & Knowledge Retrieval System

An offline, multimodal document processing and question-answering application built with **Python, Streamlit, FAISS, and locally running AI models**.

The system extracts information from documents, images, audio, and videos, converts the extracted content into searchable text chunks, and uses Retrieval-Augmented Generation (RAG) to answer questions using information from uploaded files.

## Features

- **Multi-format ingestion:** Supports PDF, DOCX, images, audio, and video.
- **Document extraction:** Extracts text from PDF and Word documents.
- **Image OCR:** Uses Tesseract to extract visible text from images.
- **Audio transcription:** Uses Whisper to convert speech into text.
- **Video processing:** Uses FFmpeg to extract audio and video frames, Whisper for transcription, and Tesseract OCR for visible text.
- **Text preprocessing and chunking:** Cleans extracted content and divides it into smaller chunks.
- **Semantic embeddings:** Converts text into vector representations using Sentence Transformers.
- **Vector search:** Uses FAISS to retrieve relevant document chunks.
- **Local question answering:** Uses Qwen 2.5 0.5B Instruct for answer generation.
- **Evidence validation:** Checks generated answers against retrieved context and returns a fallback when sufficient evidence is unavailable.
- **Local processing:** Document processing, retrieval, and answer generation run locally without external LLM APIs.

## Supported File Formats

| Category | Formats | Processing |
|---|---|---|
| Documents | PDF, DOCX | Text extraction |
| Images | PNG, JPG, JPEG | Tesseract OCR |
| Audio | WAV, MP3 | Whisper transcription |
| Videos | MP4, AVI, MOV, MKV, WEBM | FFmpeg, Whisper, OCR |

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application logic |
| Streamlit | Interactive user interface |
| Sentence Transformers | Semantic embedding generation |
| FAISS | Vector indexing and similarity search |
| Hugging Face Transformers | Local language model integration |
| Qwen 2.5 0.5B Instruct | Local answer generation |
| Whisper Base | Audio transcription |
| Tesseract OCR | Text extraction from images and video frames |
| FFmpeg | Video and audio processing |
| PyTorch | Deep learning model execution |
| pdfplumber | PDF text extraction |
| python-docx | Word document processing |

## System Architecture

```text
                  USER
                   |
                   v
            Streamlit Interface
                   |
                   v
             File Upload
                   |
                   v
             File Detection
                   |
                   v
          MULTIMODAL EXTRACTION
                   |
       +-----------+------------+
       |           |            |
       v           v            v
    PDF/DOCX     Images      Audio/Video
       |           |            |
       v           v            v
   Text        Tesseract    FFmpeg + Whisper
   Extraction    OCR       + Frame OCR
       |           |            |
       +-----------+------------+
                   |
                   v
             Extracted Text
                   |
                   v
             Text Cleaning
                   |
                   v
              Chunking
                   |
                   v
          Sentence Transformer
              Embeddings
                   |
                   v
              FAISS Index
                   |
                   v
             User Question
                   |
                   v
          Question Embedding
                   |
                   v
          Similarity Retrieval
                   |
                   v
          Relevant Text Chunks
                   |
                   v
           Local Qwen Model
                   |
                   v
          Evidence Validation
                   |
                   v
             Final Answer
```

## How the System Works

1. **File upload:** Users upload supported files through the Streamlit interface.
2. **File identification:** The backend identifies the file extension and selects the appropriate extraction method.
3. **Content extraction:** Text is extracted directly from documents, OCR is applied to images, and speech is transcribed from audio and video.
4. **Text cleaning:** Extracted content is cleaned and prepared for processing.
5. **Chunking:** The text is divided into smaller segments to make retrieval more manageable.
6. **Embedding generation:** Sentence Transformers converts each chunk into a numerical vector.
7. **Indexing:** FAISS stores the vectors for similarity-based retrieval.
8. **Question processing:** The user's question is converted into an embedding.
9. **Retrieval:** FAISS finds relevant chunks from the indexed content.
10. **Answer generation:** The retrieved context and question are passed to the local Qwen model.
11. **Evidence validation:** The generated response is checked against the retrieved context. If sufficient evidence is unavailable, the application returns:

   `Information not available in the provided document.`

## Model Selection and Justification

The project uses compact models that can run locally, avoiding dependence on external inference APIs.

### 1. Sentence Transformer — `all-MiniLM-L6-v2`

**Purpose:** Convert text chunks and user questions into embeddings.

**Why it was selected:**
- Designed for sentence-level semantic representation.
- Relatively lightweight compared with larger embedding models.
- Provides a practical balance between embedding quality, speed, and local resource usage.
- Suitable for semantic similarity search in a local RAG application.

**Alternative considered:** Larger sentence-transformer models could provide different retrieval characteristics but generally require more computational resources.

### 2. Qwen — `Qwen2.5-0.5B-Instruct`

**Purpose:** Generate answers using retrieved document context.

**Why it was selected:**
- Compact model with approximately 0.5 billion parameters.
- Instruction-tuned for following question-and-answer prompts.
- More practical for local inference than substantially larger language models.
- Supports a privacy-oriented workflow without sending document content to an external LLM API.

**Trade-off:** Its smaller size reduces hardware requirements but also limits reasoning capability and answer reliability compared with larger models. Therefore, the application includes evidence validation and an unavailable-information fallback.

### 3. Whisper — `base`

**Purpose:** Convert audio into text.

**Why it was selected:**
- Pretrained speech-recognition model.
- Supports multilingual speech transcription.
- The base variant provides a practical compromise between transcription quality, model size, and processing time.
- Can run locally after the model weights have been downloaded.

**Trade-off:** Larger Whisper variants may improve transcription quality but require more processing resources and time.

### 4. FAISS

**Purpose:** Store and search document embeddings.

**Why it was selected:**
- Developed for efficient similarity search over dense vectors.
- Supports local vector indexing without requiring a hosted vector database.
- Integrates directly with NumPy and embedding workflows.
- Suitable for a standalone RAG application.

### 5. Tesseract OCR

**Purpose:** Extract visible text from images and video frames.

**Why it was selected:**
- Open-source OCR engine.
- Runs locally.
- Supports text extraction without external OCR APIs.

### 6. FFmpeg

**Purpose:** Extract audio and frames from video files.

**Why it was selected:**
- Supports multiple video formats.
- Provides audio extraction and frame sampling.
- Integrates with the Whisper and OCR processing pipeline.

## Installation and Setup

### Prerequisites

- Python 3.12
- FFmpeg
- Tesseract OCR
- Git (for cloning the repository)

Ensure FFmpeg is available through the system PATH.

Configure the Tesseract executable path in the application according to your local installation.

### 1. Clone the Repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Offline-Document-Processing-Knowledge-Retrieval
```

### 2. Create a Virtual Environment

Windows PowerShell:

```powershell
py -3.12 -m venv .venv
```

Activate it:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Run the Application

```powershell
streamlit run app.py
```

Open the local address displayed in the terminal, usually:

```text
http://localhost:8501
```

## Models Used

| Component | Model / Tool |
|---|---|
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` |
| Local LLM | `Qwen/Qwen2.5-0.5B-Instruct` |
| Speech-to-text | Whisper `base` |
| Vector search | FAISS |
| OCR | Tesseract |
| Media processing | FFmpeg |

**First-run note:** Model weights may need to be downloaded and cached before the application can run fully offline. Subsequent execution can use the cached models.

## Project Structure

```text
Offline-Document-Processing-Knowledge-Retrieval/
│
├── app.py
├── backend.py
├── requirements.txt
├── README.md
├── ARCHITECTURE.md
│
├── .gitignore
└── runtime data/
    ├── uploaded files/
    ├── vector indexes/
    └── session metadata/
```

*The runtime directory names are illustrative; the actual locations depend on the application's configuration.*

## Limitations

- Answer quality depends on extraction accuracy and retrieval relevance.
- OCR performance depends on image quality and text visibility.
- Speech transcription may misrecognize names and technical terms.
- Video processing extracts selected frames and does not perform full visual scene understanding.
- The compact local language model has limited reasoning capability.
- Evidence validation uses application-level checks and does not guarantee complete semantic verification.
- Initial model downloads may require an internet connection.

## Future Scope

- Improved semantic and section-aware chunking.
- Retrieval reranking and improved search strategies.
- Stronger semantic answer verification.
- Visual understanding of video frames.
- Additional document format support.

## Key Highlights

- Multimodal document processing.
- Retrieval-Augmented Generation (RAG).
- Local LLM-based question answering.
- FAISS-based semantic retrieval.
- OCR and speech-to-text integration.
- Privacy-oriented local execution.

## Architecture Documentation

For detailed architectural decisions, model-selection reasoning, alternatives, and trade-offs, refer to [`ARCHITECTURE.md`](ARCHITECTURE.md).

---

**Project:** Offline Document Processing & Knowledge Retrieval System  
**Language:** Python  
**Interface:** Streamlit  
**Architecture:** Retrieval-Augmented Generation (RAG)