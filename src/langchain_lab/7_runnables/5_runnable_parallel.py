import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel


GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")


prompt_1 = PromptTemplate(
    template="Generate a tweet about {topic}",
    input_variables=["topic"]
)

prompt_2 = PromptTemplate(
    template="Generate a LinkedIn post about {topic}",
    input_variables=["topic"]
)

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2
)

parser = StrOutputParser()

chain = RunnableParallel({
        "tweet": RunnableSequence(prompt_1, llm, parser),
        "linked": RunnableSequence(prompt_2, llm, parser)
    
})

result = chain.invoke({'topic': "Shambhavi Mahamudra"})

for key, value in result.items():
    print(value)
