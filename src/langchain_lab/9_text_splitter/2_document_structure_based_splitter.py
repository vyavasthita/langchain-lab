"""
Python code splitting
"""
from langchain_text_splitters import RecursiveCharacterTextSplitter, Language
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.document_loaders import TextLoader


loader = TextLoader(file_path="data/sample_python_code.py")
document = loader.load()
python_code_text = document[0].page_content

splitter = RecursiveCharacterTextSplitter.from_language(
    language=Language.PYTHON,
    chunk_size=300, 
    chunk_overlap=0
)

result = splitter.split_text(text=python_code_text)
for row in result:
    print(row)
    print("******************************************")