import os
import time
import re
import unicodedata
import numpy as np
import faiss
import urllib.request
from docx import Document
from sentence_transformers import SentenceTransformer
from llama_cpp import Llama


# =========================================
# 1. Load Sanskrit Document (DOCX)
# =========================================

def load_docx():
    base_dir = os.path.dirname(__file__)
    file_path = os.path.join(base_dir, "../data/Rag-docs.docx")

    if not os.path.exists(file_path):
        raise FileNotFoundError("Rag-docs.docx not found inside data folder.")

    doc = Document(file_path)
    text = "\n".join([para.text for para in doc.paragraphs])
    return text


# =========================================
# 2. Preprocess Sanskrit Text
# =========================================

def preprocess(text):
    text = unicodedata.normalize("NFC", text)
    text = re.sub(r'\s+', ' ', text)
    chunks = text.split("।")
    cleaned_chunks = [chunk.strip() for chunk in chunks if len(chunk.strip()) > 40]
    return cleaned_chunks


# =========================================
# 3. Build Embedding Index (FAISS)
# =========================================

def build_index(chunks):
    print("Loading embedding model...")
    embed_model = SentenceTransformer(
        "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )

    print("Creating embeddings...")
    embeddings = embed_model.encode(chunks)

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    return embed_model, index


# =========================================
# 4. Ensure LLM Model Exists (Auto Download)
# =========================================

def ensure_model():
    base_dir = os.path.dirname(__file__)
    model_path = os.path.join(base_dir, "tinyllama.gguf")

    if not os.path.exists(model_path):
        print("TinyLlama model not found. Downloading...")
        url = "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
        urllib.request.urlretrieve(url, model_path)
        print("Model download complete.")

    return model_path


# =========================================
# 5. Load LLM (CPU Only)
# =========================================

def load_llm():
    print("Preparing TinyLlama (CPU inference)...")
    model_path = ensure_model()

    llm = Llama(
        model_path=model_path,
        n_ctx=1024,
        n_threads=4
    )

    return llm


# =========================================
# 6. Retrieve Relevant Context
# =========================================

def retrieve(query, embed_model, index, chunks, top_k=2):
    query_embedding = embed_model.encode([query])
    D, I = index.search(np.array(query_embedding), top_k)
    context = "\n".join([chunks[i] for i in I[0]])
    return context


# =========================================
# 7. Generate Answer from LLM
# =========================================

def generate_answer(query, context, llm):

    prompt = f"""<|system|>
You are a helpful assistant.
Answer clearly in simple English.
Use only the Sanskrit context.
Do not repeat the question.
Do not invent information.
<|user|>
Context:
{context}

Question:
{query}
<|assistant|>
"""

    output = llm(
        prompt,
        max_tokens=200,
        temperature=0.2,
        stop=["<|user|>", "Question:"]
    )

    return output["choices"][0]["text"].strip()


# =========================================
# 8. Main Program
# =========================================

def main():

    print("===== Sanskrit RAG System (CPU Only) =====\n")

    print("Loading document...")
    raw_text = load_docx()

    print("Preprocessing text...")
    chunks = preprocess(raw_text)

    if len(chunks) == 0:
        print("No valid Sanskrit chunks found after preprocessing.")
        return

    print(f"Total chunks created: {len(chunks)}")

    embed_model, index = build_index(chunks)
    llm = load_llm()

    print("\nSystem Ready. Type 'exit' to quit.\n")

    while True:
        query = input("Enter Sanskrit query: ")

        if query.lower() == "exit":
            break

        start_time = time.time()

        context = retrieve(query, embed_model, index, chunks)
        answer = generate_answer(query, context, llm)

        end_time = time.time()

        print("\nRetrieved Context:\n", context)
        print("\nAnswer:\n", answer)
        print(f"\nResponse Time: {round(end_time - start_time, 2)} seconds\n")


if __name__ == "__main__":
    main()
