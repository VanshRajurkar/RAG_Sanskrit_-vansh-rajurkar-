# Sanskrit RAG System (CPU Only)

## Overview
This project implements a Retrieval-Augmented Generation (RAG) system for Sanskrit documents.  
The system operates entirely on CPU and answers user queries using context retrieved from provided Sanskrit texts.

## Architecture

1. Document Loader (DOCX)
2. Sanskrit Preprocessing (Unicode normalization + chunking)
3. Embedding Model (SentenceTransformers - multilingual MiniLM)
4. FAISS Vector Index (CPU)
5. Quantized TinyLlama (1.1B) for generation
6. CLI Query Interface

## Folder Structure

san_project/
│
├── code/
│     main.py
│
├── data/
│     Rag-docs.docx
│
├── requirements.txt
│
└── README.md

## Setup Instructions

1. Install dependencies:
   pip install -r requirements.txt

2. Run the system:
   cd code
   python main.py

Note:
The TinyLlama model will automatically download on first execution.

## Performance

- CPU-only inference
- Average response time: 15–35 seconds
- FAISS retrieval latency: < 10 ms

## Constraints

- No GPU used
- No external API calls
- Fully local execution
