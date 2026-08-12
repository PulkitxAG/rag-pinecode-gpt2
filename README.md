# RAG Pipeline using Pinecone and GPT-2

This project demonstrates a basic Retrieval Augmented Generation (RAG)
pipeline using Pinecone Vector Database and GPT-2.

## Technologies Used

- Python
- Pinecone
- Sentence Transformers
- GPT-2
- Hugging Face Transformers

## Pipeline

Documents
    ↓
Embedding Model
    ↓
Pinecone Vector Database
    ↓
User Query
    ↓
Query Embedding
    ↓
Similarity Search
    ↓
Relevant Context
    ↓
GPT-2
    ↓
Generated Answer

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt