
from sentence_transformers import SentenceTransformer

# 1. Load a pretrained embedding model
print("Loading embedding model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# 2. Create sample sentences
sentences = [
    "AI, Artificial Intelligence is the ability of a computer to behave like human.",
    "Artificial intelligence enables machines to perform tasks.",
    "Nepal is a small landlock country which lies in the laps of mountainsp."
]

# 3. Convert sentences into embeddings
embeddings = model.encode(sentences)

# 4. Display embedding information
print("\nEmbedding generation successful!")

print("Number of sentences:", len(sentences))
print("Embedding shape:", embeddings.shape)

# 5. Calculate similarity between sentences
similarities = model.similarity(
    embeddings,
    embeddings
)

print("\nSimilarity scores:")

for i in range(len(sentences)):
    for j in range(len(sentences)):
        print(
            f"Sentence {i + 1} vs Sentence {j + 1}: "
            f"{similarities[i][j].item():.4f}"
        )
