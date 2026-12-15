from langchain_chroma import Chroma
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_core.documents.base import Document

# Step 1: Your source documents
documents = [
    Document(page_content="LangChain helps developers build LLM applications easily."),
    Document(page_content="Chroma is a vector database optimized for LLM-based search."),
    Document(page_content="Embeddings convert text into high-dimensional vectors."),
    Document(page_content="OpenAI provides powerful embedding models."),
]

vector_store = Chroma(
    embedding_function=FastEmbedEmbeddings(),
    persist_directory='data/chroma_db',
    collection_name='sample'
)

vector_docs = vector_store.add_documents(documents)

retriever = vector_store.as_retriever(search_kwargs={"k": 2})

query = "What is chroma used for?"

results = retriever.invoke(query)

for i, doc in enumerate(results):
    print(f"\n--- Result {i+1} ---")
    print(doc.page_content)