"""
PDF Question Answering with RAG (Retrieval-Augmented Generation)
=================================================================
Upload a PDF, ask questions, and get answers based ONLY on the document.

How it works (the RAG pipeline):
  1. READ      -> extract text from each PDF page (pypdf)
  2. CHUNK     -> split the text into small overlapping pieces
  3. EMBED     -> turn each chunk into a vector of numbers (sentence-transformers)
  4. INDEX     -> store the vectors in a fast search index (FAISS)
  5. RETRIEVE  -> for a question, find the 4 most similar chunks
  6. GENERATE  -> give those chunks + the question to an LLM (Groq) to answer

Run locally with:  streamlit run app.py
"""

import io

import faiss
import numpy as np
import streamlit as st
from groq import Groq
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

# ----------------------------------------------------------------------------
# Settings (change these to experiment!)
# ----------------------------------------------------------------------------
CHUNK_SIZE = 800          # characters per chunk
CHUNK_OVERLAP = 100       # characters shared between neighbouring chunks
TOP_K = 4                 # number of chunks retrieved for each question
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
GROQ_MODEL = "llama-3.1-8b-instant"
NOT_FOUND_MESSAGE = "I could not find this information in the uploaded document"

# The system prompt tells the LLM how it must behave.
SYSTEM_PROMPT = f"""You are a careful assistant that answers questions about an uploaded PDF document.

Rules you must follow:
1. Answer ONLY using the context provided in the user's message. Never use outside knowledge.
2. Every chunk of context starts with a page label such as [Page 3]. Cite the page(s) you used
   in your answer, for example: "The warranty lasts two years [Page 3]."
3. If the answer is not in the context, reply exactly with:
   "{NOT_FOUND_MESSAGE}."
4. Be clear and concise. Do not invent facts."""


# ----------------------------------------------------------------------------
# Step 0: Page configuration (must be the first Streamlit command)
# ----------------------------------------------------------------------------
st.set_page_config(page_title="Chat with your PDF", page_icon="📄", layout="wide")
st.title("📄 Chat with your PDF (RAG)")
st.caption("Upload a PDF in the sidebar, then ask questions. Answers come strictly from the document.")


# ----------------------------------------------------------------------------
# Steps 1-2: Read the PDF and split it into chunks
# ----------------------------------------------------------------------------
def extract_pages(file_bytes: bytes) -> list[tuple[int, str]]:
    """Return a list of (page_number, text) for every page that has text.

    Empty pages (for example scanned images with no text layer) are skipped
    so the app never crashes on them.
    """
    reader = PdfReader(io.BytesIO(file_bytes))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""  # a broken page should not stop the whole upload
        text = text.strip()
        if text:  # skip empty / scanned pages
            pages.append((page_number, text))
    return pages


def split_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into pieces of `chunk_size` characters.

    Each piece starts `chunk_size - overlap` characters after the previous one,
    so neighbouring chunks share `overlap` characters. This keeps sentences that
    fall on a boundary from losing their context.
    """
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(text), step):
        piece = text[start:start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(text):
            break  # the rest of the text is already covered
    return chunks


def build_chunks(file_bytes: bytes) -> list[str]:
    """Create all chunks for a PDF, each prefixed with its page label."""
    chunks = []
    for page_number, text in extract_pages(file_bytes):
        for piece in split_text(text, CHUNK_SIZE, CHUNK_OVERLAP):
            chunks.append(f"[Page {page_number}] {piece}")
    return chunks


# ----------------------------------------------------------------------------
# Steps 3-4: Embeddings + FAISS index (both cached)
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading embedding model (first run only)...")
def load_embedding_model() -> SentenceTransformer:
    """Load the embedding model once and reuse it for every rerun."""
    return SentenceTransformer(EMBEDDING_MODEL)


@st.cache_resource(show_spinner="Reading the PDF and building the search index...")
def build_index(file_bytes: bytes, file_name: str):
    """Build the FAISS index for one PDF.

    Streamlit caches the result using the arguments (file bytes + file name) as
    the key. A NEW PDF has different bytes, so the index is rebuilt. Asking more
    questions about the SAME PDF reuses the cached index instantly.

    Returns (index, chunks), or (None, []) if the PDF has no readable text.
    """
    chunks = build_chunks(file_bytes)
    if not chunks:
        return None, []

    model = load_embedding_model()
    # normalize_embeddings=True makes every vector length 1, so the inner
    # product (dot product) equals cosine similarity.
    embeddings = model.encode(chunks, normalize_embeddings=True, show_progress_bar=False)
    embeddings = np.asarray(embeddings, dtype="float32")  # FAISS requires float32

    index = faiss.IndexFlatIP(embeddings.shape[1])  # exact inner-product search
    index.add(embeddings)
    return index, chunks


# ----------------------------------------------------------------------------
# Steps 5-6: Retrieve the best chunks and ask Groq
# ----------------------------------------------------------------------------
def retrieve_chunks(question: str, index, chunks: list[str], k: int = TOP_K) -> list[str]:
    """Return the k chunks most similar to the question."""
    model = load_embedding_model()
    query_vector = model.encode([question], normalize_embeddings=True, show_progress_bar=False)
    query_vector = np.asarray(query_vector, dtype="float32")

    k = min(k, len(chunks))  # a tiny PDF may have fewer than k chunks
    _scores, ids = index.search(query_vector, k)
    return [chunks[i] for i in ids[0] if i != -1]


def ask_groq(api_key: str, question: str, retrieved: list[str]) -> str:
    """Send the retrieved context and the question to Groq and return the answer."""
    client = Groq(api_key=api_key)
    context = "\n\n".join(retrieved)
    user_message = f"Context from the PDF:\n{context}\n\nQuestion: {question}"

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        temperature=0.1,  # low temperature = focused, factual answers
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    )
    return response.choices[0].message.content


def show_chunks(chunks: list[str]) -> None:
    """Classroom feature: show exactly which chunks the answer was based on."""
    with st.expander("🔍 View Retrieved RAG Chunks"):
        for number, chunk in enumerate(chunks, start=1):
            st.markdown(f"**Chunk {number}**")
            st.text(chunk)  # st.text shows the raw text without markdown formatting


# ----------------------------------------------------------------------------
# Sidebar: file upload + API key
# ----------------------------------------------------------------------------
def get_secret_api_key() -> str:
    """Look for GROQ_API_KEY in Streamlit secrets (used on Streamlit Cloud)."""
    try:
        return st.secrets["GROQ_API_KEY"]
    except Exception:
        # No secrets file, or no such key -> fall back to the password box.
        return ""


with st.sidebar:
    st.header("⚙️ Setup")
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    api_key = get_secret_api_key()
    if api_key:
        st.success("GROQ_API_KEY loaded from Streamlit secrets.")
    else:
        api_key = st.text_input(
            "GROQ_API_KEY",
            type="password",
            help="Get a free key at https://console.groq.com/keys",
        )

    if st.button("🗑️ Clear chat"):
        st.session_state.messages = []
        st.rerun()


# ----------------------------------------------------------------------------
# Chat history lives in st.session_state so it survives Streamlit reruns
# ----------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []  # each item: {"role", "content", "chunks"}

# If the user uploads a different PDF, start with a fresh conversation.
current_file_id = (uploaded_file.name, uploaded_file.size) if uploaded_file else None
if st.session_state.get("file_id") != current_file_id:
    st.session_state.file_id = current_file_id
    st.session_state.messages = []

# Stop early with a friendly hint until we have a PDF.
if uploaded_file is None:
    st.info("👈 Upload a PDF in the sidebar to get started.")
    st.stop()

# Build (or fetch from cache) the search index for this PDF.
index, doc_chunks = build_index(uploaded_file.getvalue(), uploaded_file.name)
if index is None:
    st.error(
        "No readable text was found in this PDF. It may be a scanned document "
        "(images only). Please try a PDF with selectable text."
    )
    st.stop()

st.sidebar.write(f"✅ **{uploaded_file.name}** indexed: {len(doc_chunks)} chunks")

# Re-draw the earlier conversation.
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message["role"] == "assistant":
            show_chunks(message["chunks"])

# ----------------------------------------------------------------------------
# Handle a new question
# ----------------------------------------------------------------------------
question = st.chat_input("Ask a question about your PDF...")

if question:
    # Show and store the user's question.
    st.session_state.messages.append({"role": "user", "content": question, "chunks": []})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not api_key:
            st.warning("Please enter your GROQ_API_KEY in the sidebar first.")
            st.session_state.messages.pop()  # forget the unanswered question
        else:
            try:
                with st.spinner("Searching the document and thinking..."):
                    retrieved = retrieve_chunks(question, index, doc_chunks)
                    answer = ask_groq(api_key, question, retrieved)
                st.markdown(answer)
                show_chunks(retrieved)
                st.session_state.messages.append(
                    {"role": "assistant", "content": answer, "chunks": retrieved}
                )
            except Exception as error:
                # Typical causes: wrong API key, rate limit, or no internet.
                st.error(f"Something went wrong while contacting Groq: {error}")
                st.session_state.messages.pop()  # forget the unanswered question
