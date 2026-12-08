import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")

prompt = PromptTemplate(
    template="Generate 5 interesting facts about {topic}",
    input_variables=["topic"]
)

# Initialize Groq LLM
model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2
)

parser = StrOutputParser()

chain = prompt | model | parser

result = chain.invoke({"topic": "Indian Ramayan"})
print(result)

chain.get_graph().print_ascii()