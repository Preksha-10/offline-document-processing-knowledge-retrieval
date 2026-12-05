import streamlit as st
import os
import uuid
import json
import backend

# --- PAGE CONFIG ---
st.set_page_config(page_title="RAG Workspace", layout="wide")

# --- INITIALIZATION ---
def load_models():
    with st.spinner("Loading AI Models..."):
        backend.initialize_models()
        return True
load_models()
st.write("Embedding model loaded:", backend.rag_system.embed_model is not None)
st.write("LLM model loaded:", backend.rag_system.llm_model is not None)

# Initialize Session State
if "sessions" not in st.session_state:
    st.session_state.sessions = {} # {id: "Name"}
if "active_session" not in st.session_state:
    # Create default session if none exists
    default_id = str(uuid.uuid4())
    st.session_state.sessions[default_id] = "New Chat"
    st.session_state.active_session = default_id

# Function to load chat history
def load_history(session_id):
    _, _, _, _, history_path = backend.get_session_paths(session_id)
    if os.path.exists(history_path):
        with open(history_path, "r") as f:
            return json.load(f)
    return []

def save_history(session_id, messages):
    _, _, _, _, history_path = backend.get_session_paths(session_id)
    with open(history_path, "w") as f:
        json.dump(messages, f)

# --- SIDEBAR: SESSIONS ---
with st.sidebar:
    st.header("🗂️ Workspaces")
    
    if st.button("➕ New Chat", type="primary"):
        new_id = str(uuid.uuid4())
        st.session_state.sessions[new_id] = "New Chat"
        st.session_state.active_session = new_id
        st.rerun()

    st.write("---")
    
    # List all sessions
    for sess_id, name in list(st.session_state.sessions.items()):
        col1, col2 = st.columns([0.8, 0.2])
        if col1.button(f"📄 {name}", key=sess_id):
            st.session_state.active_session = sess_id
            st.rerun()

# --- MAIN AREA ---
active_id = st.session_state.active_session
st.title(f"Chat: {st.session_state.sessions[active_id]}")

# Load messages for this specific session
messages = load_history(active_id)

# 1. FILE UPLOAD (Specific to this session)
with st.expander("📂 Add Documents to this Chat", expanded=True):
    uploaded_files = st.file_uploader("Upload files", accept_multiple_files=True, key=f"uploader_{active_id}")
    if st.button("Process Files"):
        if uploaded_files:
            progress = st.progress(0)
            for i, file in enumerate(uploaded_files):
                # Ingest into specific session
                doc = backend.ingest_file(file, file.name, active_id)
                if doc:
                    chunks = backend.chunk_text(doc)
                    backend.add_chunks_to_session_index(chunks, active_id)
                progress.progress((i + 1) / len(uploaded_files))
            
            # Rename chat based on first file
            if st.session_state.sessions[active_id] == "New Chat":
                st.session_state.sessions[active_id] = uploaded_files[0].name
            st.success("Files processed!")
            st.rerun()

# 2. CHAT INTERFACE
for msg in messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if "sources" in msg:
            with st.expander("View Sources"):
                for src in msg["sources"]:
                    st.caption(src['metadata']['source_path'])
                    st.text(src['text'][:150] + "...")

# 3. USER INPUT
if prompt := st.chat_input("Ask a question..."):
    # Show User Message
    st.chat_message("user").markdown(prompt)
    messages.append({"role": "user", "content": prompt})
    
    # AI Response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            # Retrieve from THIS session only
            retrieved = backend.retrieve(prompt, active_id)
            
            if retrieved:
                context = "\n".join([c["text"] for c in retrieved])
                answer = backend.generate_answer(prompt, context)
            else:
                answer = "I don't have information on this in the current files."
                retrieved = []
            
            st.markdown(answer)
            
            if retrieved:
                with st.expander("View Retrieved Text"):
                    for i, src in enumerate(retrieved, start=1):
                        st.markdown(f"**Source {i}**")
                        st.caption(src['metadata']['source_path'])
                        st.text(src['text'])

    messages.append({"role": "assistant", "content": answer, "sources": retrieved})
    save_history(active_id, messages)