from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Dataset
documents = [
    "Artificial Intelligence is the simulation of human intelligence.",
    "Machine Learning is a subset of AI.",
    "Deep Learning uses neural networks.",
    "Vector databases store embeddings for fast retrieval.",
    "RAG combines retrieval and generation."
]

# Vectorize text
vectorizer = TfidfVectorizer()
doc_vectors = vectorizer.fit_transform(documents)

# Query
query = input("Ask something: ")

query_vector = vectorizer.transform([query])

# Similarity
scores = cosine_similarity(query_vector, doc_vectors)

# Best match
best_index = scores.argmax()

print("\nAnswer:")
print(documents[best_index])
