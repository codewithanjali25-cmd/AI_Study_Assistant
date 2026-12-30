
import re
import numpy as np

from rank_bm25 import BM25Okapi


def tokenize(text):
    """
    Convert text into lowercase word tokens.
    """
    return re.findall(r"\b\w+\b", text.lower())


def hybrid_search(
    query,
    model,
    index,
    chunks,
    top_k=3,
    candidate_k=10,
    similarity_threshold=0.20,
    alpha=0.5,
    rrf_k=60
):
    """
    Combine FAISS semantic search and BM25 keyword search
    using Reciprocal Rank Fusion (RRF).
    """

    if not chunks:
        return []

    if not 0 <= alpha <= 1:
        raise ValueError("Alpha must be between 0 and 1.")

    if top_k <= 0 or candidate_k <= 0:
        raise ValueError("top_k and candidate_k must be positive.")

    # -----------------------------------
    # 1. TOKENIZE DOCUMENT CHUNKS
    # -----------------------------------

    tokenized_chunks = [
        tokenize(chunk["text"])
        for chunk in chunks
    ]

    # -----------------------------------
    # 2. BM25 KEYWORD SEARCH
    # -----------------------------------

    bm25 = BM25Okapi(tokenized_chunks)

    query_tokens = tokenize(query)

    bm25_scores = bm25.get_scores(query_tokens)

    bm25_order = np.argsort(bm25_scores)[::-1]

    bm25_rankings = {}

    for position, idx in enumerate(
        bm25_order[:candidate_k],
        start=1
    ):
        if bm25_scores[idx] > 0:
            bm25_rankings[int(idx)] = position

    # -----------------------------------
    # 3. FAISS SEMANTIC SEARCH
    # -----------------------------------

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embedding = np.asarray(
        query_embedding,
        dtype=np.float32
    )

    search_k = min(candidate_k, index.ntotal)

    vector_rankings = {}
    vector_scores = {}

    if search_k > 0:

        scores, indices = index.search(
            query_embedding,
            search_k
        )

        rank = 1

        for score, idx in zip(scores[0], indices[0]):

            if idx == -1:
                continue

            score = float(score)

            if score < similarity_threshold:
                continue

            idx = int(idx)

            vector_rankings[idx] = rank
            vector_scores[idx] = score

            rank += 1

    # -----------------------------------
    # 4. RECIPROCAL RANK FUSION
    # -----------------------------------

    all_indices = (
        set(vector_rankings.keys())
        | set(bm25_rankings.keys())
    )

    results = []

    for idx in all_indices:

        vector_rank = vector_rankings.get(idx)
        bm25_rank = bm25_rankings.get(idx)

        hybrid_score = 0.0

        if vector_rank is not None:
            hybrid_score += alpha / (rrf_k + vector_rank)

        if bm25_rank is not None:
            hybrid_score += (1 - alpha) / (rrf_k + bm25_rank)

        results.append({
            "chunk": chunks[idx],
            "hybrid_score": hybrid_score,
            "similarity_score": vector_scores.get(idx),
            "bm25_score": float(bm25_scores[idx]),
            "vector_rank": vector_rank,
            "bm25_rank": bm25_rank
        })

    # -----------------------------------
    # 5. SORT FINAL RESULTS
    # -----------------------------------

    results.sort(
        key=lambda item: item["hybrid_score"],
        reverse=True
    )

    return results[:top_k]
