from typing import List
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, FetchedTranscriptSnippet
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS, VectorStore
from langchain_core.documents.base import Document
from langchain_groq import ChatGroq
from langchain_community.embeddings import FastEmbedEmbeddings
from langchain_core.runnables import RunnableParallel, RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser


class YouTubeChatBot:
    def __init__(self):
        self._transcript: List[FetchedTranscriptSnippet] | None = None
        self._ytt_api: YouTubeTranscriptApi = YouTubeTranscriptApi()
        self._embedding_model: FastEmbedEmbeddings = None
        self._vector_store: VectorStore = None

    def initialize_embedding_model(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        # Initialize embedding model
        self._embedding_model = FastEmbedEmbeddings(
            model_name=model_name
        )

    def get_transcript(self, video_id: str, language: str = ["en"]) -> List[FetchedTranscriptSnippet] | None:
        try:
            # If you don’t care which language, this returns the “best” one
            self._transcript: List[FetchedTranscriptSnippet] = self._ytt_api.fetch(video_id=video_id, languages=language)

            # for snippet in self._transcript:
            #     print(f"Start: {snippet.start}, Duration: {snippet.duration}, Text: {snippet.text}")

        except TranscriptsDisabled:
            print("No captions available for this video.")

    def get_documents(self, chunk_size: int, chunk_overlap: int) -> List[Document]:
        splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        transcript_text = [snippet.text for snippet in self._transcript]
        return splitter.create_documents(transcript_text)

    def add_embeddings(self):
        self._vector_store: VectorStore = FAISS.from_documents(documents=documents, embedding=self._embedding_model)
        # print(self._vector_store.index_to_docstore_id)

    def format_documents(self, documents: List[Document]):
        return "\n\n".join(document.page_content for document in documents)


if __name__ == '__main__':
    youtube_chatbot = YouTubeChatBot()

    # Step 1a - Indexing (Document Ingestion)
    video_id = "nOZ-nXsePtw" # only the ID, not full URL
    youtube_chatbot.get_transcript(video_id=video_id)

    # Step 1b - Indexing (Text Splitting)
    documents: List[Document] = youtube_chatbot.get_documents(chunk_size=1000, chunk_overlap=200)

    youtube_chatbot.initialize_embedding_model()

    youtube_chatbot.add_embeddings()
        
    llm = ChatGroq(
                model="openai/gpt-oss-120b",
                temperature=1.8
            )

    retriever = youtube_chatbot._vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})

    parallel_chain = RunnableParallel({
        "context": retriever | RunnableLambda(youtube_chatbot.format_documents),
        "question": RunnablePassthrough()

    })

    parallel_chain.invoke("What is logic to magic?")

    parser = StrOutputParser()

    prompt = PromptTemplate(
        template="""
        You are a helpful assistant.
        Answer ONLY from the provided transcript context.
        If the context is insufficient, just say you don't know.

        {context}
        Question: {question}
        """,
        input_variables = ['context', 'question']
    )

    chain = parallel_chain | prompt | llm | parser

    response = chain.invoke("What is logic to magic?")

    print(response)
