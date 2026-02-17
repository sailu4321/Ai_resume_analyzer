import faiss
import numpy as np
from numpy.linalg import norm


def create_faiss_index(embeddings):
    embeddings = embeddings.astype("float32")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    return index


def retrieve_top_chunks(query_embedding, index, chunks, top_k=3):
    query_embedding = query_embedding.astype("float32")
    distances, indices = index.search(query_embedding, top_k)
    return [chunks[i] for i in indices[0]]


def calculate_similarity_score(query_embedding, embeddings):
    similarities = []

    for emb in embeddings:
        similarity = np.dot(query_embedding[0], emb) / (
            norm(query_embedding[0]) * norm(emb) + 1e-8
        )
        similarities.append(similarity)

    # Use average instead of max
    avg_similarity = sum(similarities) / len(similarities)

    score = int(avg_similarity * 100)

    # Boost slightly for better scaling
    score = int(score * 1.4)

    if score > 100:
        score = 100

    if score < 5:
        score = 5

    return score