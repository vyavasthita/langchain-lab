import os
from langchain_groq import ChatGroq


GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2,
    max_tokens=2000
)

# Invoke model
response = llm.invoke(
    "Who is capital of Rajasthan, India?"
)

print(response.content)