import streamlit as st
import os
import backend  # Importing your new backend module

# --- PAGE CONFIG ---
st.set_page_config(page_title="Offline RAG", layout="wide")
st.title("🤖 Offline Multi-Modal RAG System")

# --- INITIALIZATION (Cached) ---
@st.cache_resource
def load_rag_system():
    with st.spinner("Loading AI Models (Embedding + LLM)..."):
        backend.initialize_models()
        return True

# Load models immediately on startup
load_rag_system()

# Ensure data directory exists
if not os.path.exists("data"):
    os.makedirs("data")

# --- SESSION STATE ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- SIDEBAR: INGESTION ---
with st.sidebar:
    st.header("📂 Add Data")
    uploaded_files = st.file_uploader(
        "Upload PDF, Docx, Image, Audio", 
        accept_multiple_files=True
    )
    
    if st.button("Process Files", type="primary"):
        if uploaded_files:
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            for i, file in enumerate(uploaded_files):
                status_text.text(f"Processing {file.name}...")
                
                # Save file locally so backend can read it
                file_path = os.path.join("data", file.name)
                with open(file_path, "wb") as f:
                    f.write(file.getbuffer())
                
                # Call backend ingestion
                doc = backend.ingest_file(file_path)
                if doc:
                    chunks = backend.chunk_text(doc)
                    backend.add_chunks_to_index(chunks)
                
                progress_bar.progress((i + 1) / len(uploaded_files))
            
            status_text.text("✅ All files ingested successfully!")
            st.success("Knowledge base updated.")
        else:
            st.warning("Please upload files first.")

    st.divider()
    
    # Debug: Show index stats
    if backend.rag_system.index:
        st.write(f"**Indexed Chunks:** {backend.rag_system.index.ntotal}")

# --- MAIN CHAT ---
# Display history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander("View Sources"):
                for src in msg["sources"]:
                    st.caption(f"📄 {src['metadata']['source_path']}")
                    st.text(src['text'][:200] + "...")

# Handle Input
if prompt := st.chat_input("Ask a question about your files..."):
    # 1. User Message
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # 2. Assistant Logic
    with st.chat_message("assistant"):
        with st.spinner("Searching documents & generating answer..."):
            
            # A) Retrieve
            retrieved_chunks = backend.retrieve(prompt)
            
            # B) Generate
            if retrieved_chunks:
                context_text = "\n\n".join([c["text"] for c in retrieved_chunks])
                answer = backend.generate_answer(prompt, context_text)
            else:
                answer = "I couldn't find any relevant information in the uploaded documents."
                retrieved_chunks = []
            
            st.markdown(answer)
            
            if retrieved_chunks:
                with st.expander("View Sources"):
                    for src in retrieved_chunks:
                        st.caption(f"📄 {src['metadata']['source_path']}")
                        st.text(src['text'][:200] + "...")
    
    # 3. Save History
    st.session_state.messages.append({
        "role": "assistant", 
        "content": answer,
        "sources": retrieved_chunks
    })