import os
from dotenv import load_dotenv

from pinecone import Pinecone, ServerlessSpec
from sentence_transformers import SentenceTransformer
from transformers import pipeline


# ==============================
# 1. Load Pinecone API Key
# ==============================

load_dotenv()

API_KEY = os.getenv("PINECONE_API_KEY")

pc = Pinecone(api_key=API_KEY)

INDEX_NAME = "rag-demo"


# ==============================
# 2. Create Pinecone Index
# ==============================

if not pc.has_index(INDEX_NAME):

    pc.create_index(
        name=INDEX_NAME,
        dimension=384,
        metric="cosine",
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"
        )
    )

index = pc.Index(INDEX_NAME)


# ==============================
# 3. Load Embedding Model
# ==============================

print("Loading embedding model...")

embedder = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


# ==============================
# 4. Documents
# ==============================

documents = [
    "RAG stands for Retrieval Augmented Generation.",
    "RAG combines information retrieval with text generation.",
    "Pinecone is a vector database used for storing and searching embeddings.",
    "GPT-2 is a language model developed by OpenAI.",
    "Machine learning allows computers to learn patterns from data.",
    "Python is a high-level programming language."
]


# ==============================
# 5. Create Embeddings
# ==============================

vectors = embedder.encode(documents).tolist()


# ==============================
# 6. Store in Pinecone
# ==============================

index.upsert(
    vectors=[
        {
            "id": str(i),
            "values": vectors[i],
            "metadata": {
                "text": documents[i]
            }
        }
        for i in range(len(documents))
    ]
)


# ==============================
# 7. Load GPT-2
# ==============================

print("Loading GPT-2...")

generator = pipeline(
    "text-generation",
    model="gpt2"
)

print("GPT-2 loaded successfully!")


# ==============================
# 8. Ask Questions
# ==============================

while True:

    query = input("\nQuestion: ")

    if query.lower() == "exit":
        print("Program ended.")
        break


    # ==============================
    # 9. Convert Question to Vector
    # ==============================

    query_vector = embedder.encode(query).tolist()


    # ==============================
    # 10. Search Pinecone
    # ==============================

    result = index.query(
        vector=query_vector,
        top_k=2,
        include_metadata=True
    )


    # ==============================
    # 11. Get Context
    # ==============================

    context = ""

    for match in result["matches"]:
        context += match["metadata"]["text"] + "\n"


    print("\nRetrieved Context:")
    print(context)


    # ==============================
    # 12. Create Prompt
    # ==============================

    prompt = f"""
Context:
{context}

Question:
{query}

Answer:
"""


    # ==============================
    # 13. Generate Answer
    # ==============================

    response = generator(
        prompt,
        max_new_tokens=40,
        num_return_sequences=1,
        do_sample=False
    )


    answer = response[0]["generated_text"]


    # ==============================
    # 14. Display Answer
    # ==============================

    print("\nAnswer:")
    print(answer)