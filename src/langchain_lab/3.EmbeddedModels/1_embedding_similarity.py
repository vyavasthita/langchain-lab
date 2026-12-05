import os
from langchain_groq import ChatGroq
from sklearn.metrics.pairwise import cosine_similarity
from langchain_community.embeddings import FastEmbedEmbeddings


GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")


documents = [
    "Virat Kohli is an Indian cricketer known for his aggressive batting and leadership.",
    "MS Dhoni is a former Indian captain famous for his calm demeanor and finishing skills.",
    "Sachin Tendulkar, also known as the 'God of Cricket', holds many batting records.",
    "Rohit Sharma is known for his elegant batting and record-breaking double centuries.",
    "Jasprit Bumrah is an Indian fast bowler known for his unorthodox action and yorkers."
]

query = "Tell me about Virat Kohli."

embedding_model = FastEmbedEmbeddings(
    model_name="BAAI/bge-small-en-v1.5"
)

# Get embeddings for documents and query
doc_embeddings = embedding_model.embed_documents(documents)

query_embedding = embedding_model.embed_query(query)

# Calculate cosine similarity
similarities = cosine_similarity([query_embedding], doc_embeddings)

print(similarities)

# Find the most similar document
most_similar_idx = similarities.argmax()

print(f"Most similar document: {documents[most_similar_idx]}")
