# StudyBuddy: LLM Mini Project (26CSEE311)

A Retrieval-Augmented Generation (RAG) prototype. Upload lecture notes or PDFs, then
ask questions, get a summary, or generate a quiz, all grounded in your own material.

## How it works
1. **Ingest**: extract text from PDF/TXT, split into overlapping 800-character chunks.
2. **Retrieve**: TF-IDF + cosine similarity picks the top-k chunks for a question.
3. **Generate**: the LLM is prompted to answer *only* from those chunks (reduces hallucination).
4. **Extras**: summarization and MCQ generation via prompt engineering.

## Run
```bash
pip install -r requirements.txt
export LLM_API_KEY="your-key"        # free key: https://aistudio.google.com/apikey
streamlit run app.py
```
Any OpenAI-compatible provider works; change the Base URL and Model in the sidebar.

## Literature survey (short)
- Vaswani et al., 2017, *Attention Is All You Need*: the Transformer architecture behind LLMs.
- Devlin et al., 2018, *BERT*: bidirectional pre-training for language understanding.
- Brown et al., 2020, *Language Models are Few-Shot Learners* (GPT-3): in-context learning.
- Lewis et al., 2020, *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks*: the RAG approach used here.
- Wei et al., 2022, *Chain-of-Thought Prompting*: eliciting step-by-step reasoning.
- Ouyang et al., 2022, *InstructGPT*: aligning models with human feedback.
- Touvron et al., 2023, *LLaMA*: efficient open foundation models.
- Yao et al., 2022, *ReAct*: combining reasoning with tool use.

## Limitations and future work
TF-IDF is lexical; replacing it with embeddings plus a vector DB (FAISS/Chroma) would improve
semantic retrieval. Other ideas: citations per answer, conversation memory, evaluation set.
