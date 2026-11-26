"""StudyBuddy: a mini RAG prototype using an LLM (course 26CSEE311).

Upload notes (PDF/TXT) -> chunk -> TF-IDF retrieval -> LLM answers using only
the retrieved context. Also generates a summary and a quiz.
"""
import os
import streamlit as st
from openai import OpenAI
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="StudyBuddy", page_icon="📚")
st.title("📚 StudyBuddy: chat with your notes")

# ---------- Sidebar: LLM settings (works with Gemini, OpenAI, Groq, etc.) ----------
with st.sidebar:
    st.header("LLM settings")
    api_key = st.text_input("API key", value=os.getenv("LLM_API_KEY", ""), type="password")
    base_url = st.text_input("Base URL", value=os.getenv(
        "LLM_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/"))
    model = st.text_input("Model", value=os.getenv("LLM_MODEL", "gemini-2.0-flash"))
    top_k = st.slider("Chunks retrieved (k)", 1, 8, 4)


def read_file(f) -> str:
    if f.name.lower().endswith(".pdf"):
        return "\n".join((p.extract_text() or "") for p in PdfReader(f).pages)
    return f.read().decode("utf-8", errors="ignore")


def chunk(text: str, size: int = 800, overlap: int = 150):
    step = size - overlap
    return [text[i:i + size] for i in range(0, max(len(text), 1), step) if text[i:i + size].strip()]


def retrieve(chunks, query, k):
    vec = TfidfVectorizer(stop_words="english").fit(chunks + [query])
    sims = cosine_similarity(vec.transform([query]), vec.transform(chunks))[0]
    top = sims.argsort()[::-1][:k]
    return [chunks[i] for i in top]


def llm(system: str, user: str) -> str:
    if not api_key:
        st.error("Add your API key in the sidebar first.")
        st.stop()
    client = OpenAI(api_key=api_key, base_url=base_url)
    r = client.chat.completions.create(
        model=model, temperature=0.3,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
    return r.choices[0].message.content


files = st.file_uploader("Upload notes (PDF or TXT)", type=["pdf", "txt"], accept_multiple_files=True)
if not files:
    st.info("Upload at least one file to begin.")
    st.stop()

text = "\n".join(read_file(f) for f in files)
chunks = chunk(text)
st.caption(f"Loaded {len(text):,} characters, split into {len(chunks)} chunks.")

tab_qa, tab_sum, tab_quiz = st.tabs(["Ask", "Summary", "Quiz"])

with tab_qa:
    q = st.text_input("Ask a question about your notes")
    if q:
        ctx = retrieve(chunks, q, top_k)
        context = "\n\n---\n\n".join(ctx)
        ans = llm("Answer ONLY from the provided context. If the answer is not in it, say you "
                  "don't know. Be concise.", f"Context:\n{context}\n\nQuestion: {q}")
        st.markdown(ans)
        with st.expander("Retrieved context (for transparency)"):
            st.write(context)

with tab_sum:
    if st.button("Summarize my notes"):
        st.markdown(llm("You write clear study summaries with bullet points.",
                        "Summarize these notes:\n\n" + text[:12000]))

with tab_quiz:
    n = st.slider("Number of questions", 3, 10, 5)
    if st.button("Generate quiz"):
        st.markdown(llm("You create multiple-choice quizzes with 4 options and an answer key at the end.",
                        f"Create {n} MCQs from these notes:\n\n" + text[:12000]))
