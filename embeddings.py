
from sentence_transformers import SentenceTransformer


def load_embedding_model():
    """Load the pretrained embedding model."""

    model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2"
    )

    return model


def generate_embeddings(chunks, model):
    """Generate an embedding for each document chunk."""

    texts = [chunk["text"] for chunk in chunks]

    embeddings = model.encode(
        texts,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings


if __name__ == "__main__":

    model = load_embedding_model()

    sample_chunks = [
        {"text": "Machine learning is a branch of artificial intelligence."},
        {"text": "Deep learning uses neural networks."},
        {"text": "Nepal is a beautiful country in South Asia."}
    ]

    embeddings = generate_embeddings(sample_chunks, model)

    print("\nEmbedding generation successful!")
    print("Number of chunks:", len(sample_chunks))
    print("Embedding shape:", embeddings.shape)
    print("First embedding:", embeddings[0])
