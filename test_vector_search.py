
from embeddings import (
    load_embedding_model,
    generate_embeddings
)

from vector_store import (
    create_vector_index,
    search_similar_chunks
)


# Sample document chunks
chunks = [
    {
        "chunk_id": 1,
        "page_number": 1,
        "text": "Machine learning allows computers to learn patterns from data."
    },
    {
        "chunk_id": 2,
        "page_number": 2,
        "text": "Deep learning uses neural networks with multiple layers."
    },
    {
        "chunk_id": 3,
        "page_number": 3,
        "text": "Nepal is a landlocked country in South Asia."
    },
    {
        "chunk_id": 4,
        "page_number": 4,
        "text": "Neural networks are widely used in image recognition."
    },
    {
        "chunk_id": 5,
        "page_number": 5,
        "text": "Python is a popular programming language for AI."
    }
]


# Load embedding model
model = load_embedding_model()


# Generate document embeddings
embeddings = generate_embeddings(
    chunks,
    model
)


# Create FAISS index
index = create_vector_index(embeddings)

print("\nFAISS index created!")
print("Total vectors stored:", index.ntotal)


# Ask a question
query = "How do neural networks work?"


# Retrieve relevant chunks
results = search_similar_chunks(
    query=query,
    model=model,
    index=index,
    chunks=chunks,
    top_k=3
)


# Display search results
print("\nSearch results:")

for result in results:

    chunk = result["chunk"]

    print("\nChunk ID:", chunk["chunk_id"])
    print("Page:", chunk["page_number"])
    print("Similarity:", round(
        result["similarity_score"], 4
    ))
    print("Text:", chunk["text"])
