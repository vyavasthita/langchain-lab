import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import TextLoader
from langchain_core.documents.base import Document


GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")


prompt = PromptTemplate(
    template="Summarize this text in 50 words \n{text}",
    input_variables=["text"]
)

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2
)

parser = StrOutputParser()

loader = TextLoader(file_path="data/hatha_yoga.txt")

docs = loader.load()
doc: Document = docs[0]

page_metadata = doc.metadata
page_content = doc.page_content

chain = prompt | llm | parser
result = chain.invoke({"text": page_content})

print(result)