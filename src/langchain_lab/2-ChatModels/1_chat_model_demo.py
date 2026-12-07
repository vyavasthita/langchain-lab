import os
from langchain_groq import ChatGroq


GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")

# Initialize Groq LLM
model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=1.8
)

# Invoke model
response = model.invoke(
    "Who is capital of Karnataka, India?"
)

print(response.content)