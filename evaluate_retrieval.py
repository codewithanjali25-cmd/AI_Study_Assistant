
def evaluate_retrieval(retrieved_chunks, relevant_chunk_ids, k=3):
    """
    Evaluate retrieval using manually verified relevant chunk IDs.

    Metrics:
    - Precision@K
    - Recall@K
    - Hit Rate
    - Average similarity score
    """

    relevant_ids = set(relevant_chunk_ids)

    retrieved = retrieved_chunks[:k]

    retrieved_ids = {
        result["chunk"]["chunk_id"]
        for result in retrieved
    }

    relevant_retrieved = retrieved_ids.intersection(relevant_ids)

    precision = (
        len(relevant_retrieved) / k
        if k > 0 else 0
    )

    recall = (
        len(relevant_retrieved) / len(relevant_ids)
        if relevant_ids else 0
    )

    hit_rate = 1 if relevant_retrieved else 0

    scores = [
        result["similarity_score"]
        for result in retrieved
    ]

    average_similarity = (
        sum(scores) / len(scores)
        if scores else 0
    )

    return {
        "precision_at_k": precision,
        "recall_at_k": recall,
        "hit_rate": hit_rate,
        "average_similarity": average_similarity,
        "relevant_chunks_found": len(relevant_retrieved),
        "retrieved_chunks": len(retrieved)
    }
