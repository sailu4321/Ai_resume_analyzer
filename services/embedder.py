import numpy as np
from collections import Counter
import re


def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text


def chunk_text(text, chunk_size=300):
    words = text.split()
    chunks = []

    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i:i + chunk_size])
        chunks.append(chunk)

    return chunks


def build_vocabulary(chunks, job_description):
    vocab = set()

    # Resume words
    for chunk in chunks:
        for word in clean_text(chunk).split():
            vocab.add(word)

    # JD words (important!)
    for word in clean_text(job_description).split():
        vocab.add(word)

    return list(vocab)


def text_to_vector(text, vocab):
    text = clean_text(text)
    word_counts = Counter(text.split())
    return np.array([word_counts.get(word, 0) for word in vocab])


def create_embeddings(chunks, job_description):
    vocab = build_vocabulary(chunks, job_description)
    embeddings = [text_to_vector(chunk, vocab) for chunk in chunks]
    return np.array(embeddings), vocab


def embed_query(query, vocab):
    return np.array([text_to_vector(query, vocab)])
