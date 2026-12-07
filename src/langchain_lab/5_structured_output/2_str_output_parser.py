import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser


GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")

# Initialize Groq LLM
model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2
)

# 1st prompt -> detailed report
template_1 = PromptTemplate(
    template='Write a detailed report on {topic}',
    input_variables=['topic']
)

# 2nd prompt -> summary
template_2 = PromptTemplate(
    template='Write a 5 line summary on the following text. /n {text}',
    input_variables=['text']
)

str_output_parser = StrOutputParser()

"""
We are sending promt from template 1 to model.
Model will process it and give result.
In this result there is lots of unwanted stuff, metadata which we do not need.
We only need text from model output.
So we send this model result to str output parser.
"""
chain = template_1 | model | str_output_parser | template_2 | model | str_output_parser

result = chain.invoke({"topic": "Hatha Yoga"})

print()
print()
print(result)