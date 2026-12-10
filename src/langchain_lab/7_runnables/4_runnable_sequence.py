import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence


GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")


prompt_1 = PromptTemplate(
    template="Generate a 10 line report on {topic}",
    input_variables=["topic"]
)

prompt_2 = PromptTemplate(
    template="Provide a 1 line summary of {text}",
    input_variables=["text"]
)

# Initialize Groq LLM
model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2
)

parser = StrOutputParser()

chain = RunnableSequence(prompt_1, model, parser, prompt_2, model, parser)

result = chain.invoke({'topic': "Shambhavi Mahamudra"})
print(result)
