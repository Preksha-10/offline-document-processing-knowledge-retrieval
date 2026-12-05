# Architecture Document
## Offline Document Processing & Knowledge Retrieval System

## 1. Purpose

This document describes the architecture, technology choices, model-selection rationale, and major design decisions of the Offline Document Processing & Knowledge Retrieval System.

The application is designed to process multiple file formats, extract searchable information, retrieve relevant content, and generate answers using a locally running language model.

The primary architectural goals are:

- Local document processing and question answering.
- Support for multiple input modalities.
- Semantic retrieval of relevant information.
- Reduced dependency on external AI services.
- Modular separation between the user interface and backend processing.

## 2. Architectural Overview

The system follows a Retrieval-Augmented Generation (RAG) architecture.

Instead of passing entire documents directly to a language model, the system extracts content, divides it into chunks, converts those chunks into embeddings, and retrieves relevant content when a user asks a question.

### High-Level Architecture

```text
                 Presentation Layer
                +------------------+
                | Streamlit UI     |
                | File Upload      |
                | Chat Interface   |
                +--------+---------+
                         |
                         v
                  Application Layer
                +------------------+
                | Backend Logic    |
                | File Detection   |
                | Session Handling |
                +--------+---------+
                         |
                         v
                  Processing Layer
                +------------------+
                | PDF Extraction   |
                | DOCX Extraction  |
                | Image OCR        |
                | Audio Processing |
                | Video Processing |
                +--------+---------+
                         |
                         v
                  Text Processing
                +------------------+
                | Text Cleaning    |
                | Text Chunking    |
                +--------+---------+
                         |
                         v
                   Embedding Layer
                +------------------+
                | Sentence         |
                | Transformers     |
                +--------+---------+
                         |
                         v
                   Storage Layer
                +------------------+
                | FAISS Vector     |
                | Index            |
                | Chunk Metadata   |
                +--------+---------+
                         |
                         v
                  Retrieval Layer
                +------------------+
                | Query Embedding  |
                | Similarity Search|
                | Context Selection|
                +--------+---------+
                         |
                         v
                 Generation Layer
                +------------------+
                | Local Qwen LLM   |
                | Answer Generation|
                +--------+---------+
                         |
                         v
                 Validation Layer
                +------------------+
                | Evidence Checks  |
                | Fallback Response|
                +--------+---------+
                         |
                         v
                    Final Answer
```

## 3. Major Components

### 3.1 Presentation Layer — Streamlit

Responsible for:
- Accepting user-uploaded files.
- Providing the chat interface.
- Displaying generated answers.
- Showing retrieved source content.
- Managing user interaction and sessions.

### 3.2 Document Processing Layer

The processing layer identifies the input file type and invokes the corresponding extraction method.

| Input | Component | Output |
|---|---|---|
| PDF | pdfplumber | Extracted text |
| DOCX | python-docx | Extracted text |
| Images | Tesseract OCR | Recognized text |
| Audio | Whisper | Transcription |
| Video | FFmpeg + Whisper + Tesseract | Audio transcription and visible text |

For video processing:
1. FFmpeg extracts the audio track.
2. Whisper transcribes the extracted audio.
3. FFmpeg extracts selected video frames.
4. Tesseract attempts to recognize visible text in those frames.
5. The extracted information is combined into a text representation.

### 3.3 Text Processing Layer

Extracted content is cleaned and divided into smaller chunks.

Chunking reduces the amount of text that must be considered during retrieval and allows the application to identify relevant portions of a document.

### 3.4 Embedding Layer

Sentence Transformers converts text into dense numerical vectors.

The same embedding model is used for document chunks and user questions so that they can be compared in the same vector space.

### 3.5 Vector Storage Layer

FAISS stores the generated embeddings and supports similarity-based retrieval.

Chunk metadata is maintained so retrieved content can be associated with its source document.

### 3.6 Retrieval Layer

When a user submits a question:
1. The question is converted into an embedding.
2. FAISS searches for similar document vectors.
3. The most relevant chunks are selected.
4. Their content is passed to the language model as context.

### 3.7 Generation and Validation Layer

The local Qwen model receives the question and retrieved context.

The prompt instructs the model to answer only from the provided context and return supporting evidence.

Application-level checks validate the response. When evidence is unavailable or fails validation, the application returns:

`Information not available in the provided document.`

These checks reduce unsupported answers but do not constitute complete semantic verification.

## 4. Architecture Decision Records (ADRs)

### ADR-001: Use Retrieval-Augmented Generation

**Status:** Accepted

**Context:**

A conventional LLM can generate answers from its pretrained knowledge, which may not correspond to the contents of a user's uploaded documents.

The application needs to answer questions using the uploaded content rather than relying on general model knowledge.

**Decision:**

Use Retrieval-Augmented Generation (RAG).

**Alternatives considered:**
- Passing entire documents directly to the LLM.
- Fine-tuning a language model for every document collection.
- Using a RAG pipeline with retrieval and contextual generation.

**Justification:**

RAG retrieves relevant document content at query time and supplies it to the LLM. This avoids the need to fine-tune the model whenever a new document is uploaded.

**Consequences:**

- Documents can be indexed independently of the language model.
- Retrieved context can be inspected.
- Answer quality depends on retrieval relevance and extraction quality.

### ADR-002: Use Sentence Transformers — all-MiniLM-L6-v2

**Status:** Accepted

**Context:**

The system needs to represent document chunks and user questions as numerical vectors for semantic retrieval.

**Decision:**

Use `sentence-transformers/all-MiniLM-L6-v2`.

**Alternatives considered:**
- Keyword-based matching.
- Larger sentence-transformer models.
- Other embedding models.

**Justification:**

The selected model is compact and designed for sentence-level semantic representation. It offers a practical balance between computational requirements and semantic retrieval capabilities.

It is suitable for a local application where embedding generation should not require an external API.

**Consequences:**

- Embeddings can be generated locally.
- Semantically related text can be retrieved even when exact keywords differ.
- Retrieval quality is dependent on the embedding model and chunking strategy.

### ADR-003: Use FAISS for Vector Search

**Status:** Accepted

**Context:**

The application needs to store document embeddings and retrieve similar vectors efficiently.

**Decision:**

Use FAISS as the vector indexing and similarity-search component.

**Alternatives considered:**
- ChromaDB.
- A traditional relational database with keyword search.
- A hosted vector database.

**Justification:**

FAISS provides efficient vector similarity search and can run locally without requiring a separately hosted database service.

It integrates with NumPy arrays and the Sentence Transformers embedding workflow.

**Consequences:**

- Vector retrieval remains local.
- No hosted vector database is required.
- Index and metadata persistence must be managed by the application.

### ADR-004: Use Qwen2.5-0.5B-Instruct for Local Answer Generation

**Status:** Accepted

**Context:**

The application requires an instruction-following language model to answer questions using retrieved document context.

External LLM APIs would introduce network dependency and require document content to be sent to an external service.

**Decision:**

Use `Qwen/Qwen2.5-0.5B-Instruct`.

**Alternatives considered:**
- Larger Qwen models.
- Other locally runnable instruction-tuned models.
- Cloud-based LLM APIs.

**Justification:**

The 0.5B parameter variant is relatively compact and more practical for local execution than larger models.

The Instruct variant is designed to follow user instructions, making it suitable for context-based question answering.

It also supports the project's objective of keeping inference local.

**Consequences:**

- No external LLM inference API is required.
- Model execution has lower resource requirements than many larger models.
- Reasoning and generation quality are more limited than larger models.
- Prompt constraints and evidence validation are important because a small model can still generate unsupported information.

### ADR-005: Use Whisper Base for Speech Transcription

**Status:** Accepted

**Context:**

Audio and video files contain speech that must be converted into text before it can be indexed and searched.

**Decision:**

Use the Whisper `base` model.

**Alternatives considered:**
- Manual transcription.
- Smaller Whisper variants.
- Larger Whisper variants.
- External speech-to-text APIs.

**Justification:**

Whisper is a pretrained speech-recognition model that can run locally.

The base variant provides a practical balance between model size, transcription capability, and processing requirements.

**Consequences:**

- Speech can be transcribed without an external transcription API.
- Transcription quality can vary with accents, background noise, and audio quality.
- Larger variants may provide better accuracy but require more resources.

### ADR-006: Use Tesseract OCR for Text Extraction

**Status:** Accepted

**Context:**

Images and extracted video frames may contain useful information in the form of visible text.

**Decision:**

Use Tesseract OCR.

**Alternatives considered:**
- Manual text entry.
- Cloud-based OCR APIs.
- Other locally installed OCR engines.

**Justification:**

Tesseract is an open-source OCR engine that can process images locally without requiring an external API.

**Consequences:**

- Visible text can be converted into searchable text.
- Recognition quality depends on image resolution, orientation, and text clarity.
- OCR does not provide general visual understanding of images.

### ADR-007: Use FFmpeg for Video Processing

**Status:** Accepted

**Context:**

Video files contain both audio and visual information. The application needs to extract speech and visible text from selected frames.

**Decision:**

Use FFmpeg for audio extraction and frame sampling.

**Alternatives considered:**
- Manual frame extraction.
- Custom video decoding pipelines.
- External video-processing services.

**Justification:**

FFmpeg supports a wide range of video formats and provides reliable command-line tools for extracting audio and frames.

It integrates with Whisper for speech transcription and Tesseract for frame OCR.

**Consequences:**

- Multiple video formats can be processed.
- Frame sampling reduces the number of frames requiring OCR.
- The current pipeline does not understand general visual scenes or objects.

### ADR-008: Use Streamlit for the User Interface

**Status:** Accepted

**Context:**

The application needs an interface for file uploads, document processing, and conversational question answering.

**Decision:**

Use Streamlit.

**Alternatives considered:**
- Flask.
- FastAPI with a separate frontend.
- Desktop application frameworks.

**Justification:**

Streamlit allows the application interface to be developed directly in Python and integrates easily with the processing and RAG backend.

It is suitable for a local prototype and demonstration.

**Consequences:**

- Faster development of the user interface.
- No separate frontend framework is required.
- The application is primarily designed for local interactive use.

## 5. Security and Privacy Considerations

The architecture aims to keep document processing, embeddings, retrieval, and language-model inference on the local machine.

Important considerations:

- Model weights may need an initial internet download.
- Uploaded documents and generated indexes are stored according to the application's local storage configuration.
- Local execution does not automatically guarantee encryption or access control.
- Sensitive runtime files should not be committed to a public GitHub repository.

## 6. Current Limitations

- The language model is relatively small and may struggle with complex questions.
- Evidence validation is rule-based and cannot guarantee that every answer is semantically supported.
- OCR and transcription can introduce extraction errors.
- Video processing uses sampled frames and does not provide general visual understanding.
- Retrieval performance depends on chunking, embeddings, and similarity search.

## 7. Conclusion

The application combines multimodal extraction, semantic embeddings, vector similarity search, and local language-model inference into a single RAG workflow.

The architecture prioritizes local execution, modular processing, and document-grounded question answering while balancing model capability with computational requirements.

The selected technologies work together to provide a practical offline-oriented document knowledge retrieval system.