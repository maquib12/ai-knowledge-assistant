import streamlit as st
import requests
import uuid

BACKEND_URL = "http://127.0.0.1:8000"

st.set_page_config(page_title="AI Knowledge Assistant")

# Create session once
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())

if "vector_id" not in st.session_state:
    st.session_state.vector_id = None

st.title("📄 AI Knowledge Assistant")

st.subheader("Upload PDF")
uploaded_file = st.file_uploader("Choose a PDF", type="pdf")

if uploaded_file and st.button("Upload & Process"):
    response = requests.post(
        f"{BACKEND_URL}/upload",
        files={"file": uploaded_file}
    )
    st.session_state.vector_id = response.json()["vector_id"]
    st.success("PDF processed successfully!")

st.divider()

if st.session_state.vector_id:
    st.subheader("Ask Questions")

    question = st.text_input("Your question")

    if st.button("Ask"):
        payload = {
            "question": question,
            "vector_id": st.session_state.vector_id,
            "session_id": st.session_state.session_id
        }

        res = requests.post(f"{BACKEND_URL}/chat", json=payload)
        st.markdown("### 🤖 Answer")
        st.write(res.json()["answer"])
