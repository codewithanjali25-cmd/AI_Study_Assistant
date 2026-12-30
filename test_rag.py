
from llm import generate_answer

# Simulated chunks from a PDF
sample_chunks = [
    {
        "text": "Machine learning is a subset of artificial intelligence "
                "that enables computers to learn patterns from data.",
        "page": 2
    },
    {
        "text": "Supervised learning uses labeled training data "
                "to train a machine learning model.",
        "page": 5
    }
]

question = "What is machine learning?"

result = generate_answer(question, sample_chunks)

print("\nAI Study Assistant Answer:\n")
print(result["answer"])

print("\nSource Pages:")
print(result["sources"])
