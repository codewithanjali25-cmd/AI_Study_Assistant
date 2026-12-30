
import faiss
import numpy as np


def create_vector_index(embeddings):
    """
    Create a FAISS index from document embeddings.
    """

    # FAISS requires float32 vectors.
    embeddings = np.asarray(
        embeddings,
        dtype=np.float32
    )

    if embeddings.ndim != 2 or embeddings.shape[0] == 0:
        raise ValueError("Embeddings must be a non-empty 2D array.")

    # Create an index using inner product similarity.
    index = faiss.IndexFlatIP(embeddings.shape[1])

    # Add document vectors to the index.
    index.add(embeddings)

    return index


def search_similar_chunks(
    query,
    model,
    index,
    chunks,
    top_k=3,
    similarity_threshold=0.35,
    candidate_k=10
):
    """
    Retrieve relevant document chunks using FAISS.

    Only chunks with a similarity score greater than
    or equal to the threshold are returned.
    """
    if top_k <= 0:
        raise ValueError("top_k must be positive.")

    if candidate_k <= 0:
        raise ValueError("candidate_k must be positive.")

    # Convert the question into an embedding.
    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    # Search the FAISS index.
    k = min(top_k, index.ntotal)

    if k == 0:
        return []

    scores, indices = index.search(
        query_embedding,
        k
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        similarity_score = float(score)

        # Reject weakly related chunks.
        if similarity_score < similarity_threshold:
            continue

        results.append({
            "chunk": chunks[int(idx)],
            "similarity_score": similarity_score
        })

        #Stop after collecting enough accepted chunks
        if len(results) >= top_k:
            break

    return results
