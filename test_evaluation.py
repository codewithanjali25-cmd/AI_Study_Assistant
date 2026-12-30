
from evaluate_retrieval import evaluate_retrieval

# Simulated retrieval results.
retrieved_chunks = [
    {
        "chunk": {"chunk_id": 2},
        "similarity_score": 0.72
    },
    {
        "chunk": {"chunk_id": 3},
        "similarity_score": 0.61
    },
    {
        "chunk": {"chunk_id": 4},
        "similarity_score": 0.55
    }
]

# Manually verified relevant chunks.
relevant_chunk_ids = {2, 4, 5}

metrics = evaluate_retrieval(
    retrieved_chunks,
    relevant_chunk_ids,
    k=3
)

for metric, value in metrics.items():
    print(f"{metric}: {value}")
