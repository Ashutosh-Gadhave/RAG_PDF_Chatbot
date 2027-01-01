# RAG PDF Chatbot

A Streamlit document Q&A prototype that uses retrieval-augmented generation (RAG) to answer questions about an uploaded PDF. It helps locate passages in longer documents by retrieving chunks and supplying them as context to a language model.

## Features and workflow

Upload a PDF, ask questions and clear the displayed chat. `app.py` saves the upload as `temp.pdf` and creates a retriever.

`rag.py` loads PDF pages with PyPDF, splits them into 1,000-character chunks with 200-character overlap, embeds them with Hugging Face and builds a FAISS index.

For each question, up to three chunks are supplied to Groq's `llama-3.3-70b-versatile` with an instruction to answer from the context. Displayed history is not passed to the prompt.

## Stack and prerequisites

Python, Streamlit, LangChain, PyPDF, Hugging Face / sentence-transformers, FAISS CPU, Groq and python-dotenv.

You need Python 3, pip, Git, a Groq API key and network access. The embedding model may download on first use. No tested Python version is specified.

## Setup and usage

Clone with `git clone https://github.com/Ashutosh-Gadhave/RAG_PDF_Chatbot.git`, then `cd RAG_PDF_Chatbot` and create an environment with `python -m venv venv`.

Activate with `.\venv\Scripts\activate` (Windows) or `source venv/bin/activate` (macOS/Linux), then run `python -m pip install -r requirements.txt`.

Create `.env` in the project root with `GROQ_API_KEY=your_groq_api_key`. Replace the placeholder locally, never commit the key, and run `streamlit run app.py`.

Open the local URL shown by Streamlit, upload a text-based PDF and ask a question. Use the sidebar to clear chat; verify answers against the source.

## Project structure

`app.py` is the Streamlit entry point; `rag.py` builds the retriever. `agent.py` is separate code using `data/sample.pdf`, not imported by the app.

`tools.py` is empty; `data/` holds data and `requirements.txt` lists dependencies. `.gitignore` includes `.env`, `venv` and `temp.pdf`.

## Limitations and privacy

Answers can be wrong or omit relevant passages; no citations are shown. PyPDF extracts text, but OCR for scanned PDFs is not implemented.

The fixed `temp.pdf` is overwritten by later uploads and may remain on disk. Remove it when no longer needed; avoid confidential PDFs unless local storage and Groq data handling are acceptable.

Questions and retrieved text are sent to Groq. The index is in memory, with no persistent index or multi-user isolation in this workflow.

Dependencies are unpinned. Installation, model availability and runtime compatibility have not been independently verified; review dependency security before deployment.

## Possible future improvements

Ideas, not implemented: page citations, OCR, per-session temporary storage and cleanup, persistent indexes, dependency pinning and evaluation on representative documents.
