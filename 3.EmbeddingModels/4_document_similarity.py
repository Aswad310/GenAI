from langchain_ollama import OllamaEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Use Ollama embeddings instead of OpenAI
embedding = OllamaEmbeddings(model='nomic-embed-text:latest')

documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

query = 'Who is god of crickaat'

query_vector = embedding.embed_query(query)
document_vectors = embedding.embed_documents(documents)

similarity_scores = cosine_similarity([query_vector], document_vectors)
print("Similarity scores:")
print(similarity_scores)

# Find the most relevant document
most_similar_idx = np.argmax(similarity_scores)
print(f"\nMost relevant document (index {most_similar_idx}):")
print(documents[most_similar_idx])
print(f"Similarity score: {similarity_scores[0][most_similar_idx]:.4f}")
