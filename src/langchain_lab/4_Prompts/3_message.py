import os
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_groq import ChatGroq

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")


messages = [
    SystemMessage(content="You are a helpful assistant that translates English to Hindi."),
    HumanMessage(content="Translate the following English text to Hindi: 'Hello, how are you?'"),
]

model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2
)

ai_message = model.invoke(messages)
messages.append(AIMessage(content=ai_message.content))

for message in messages:
    print(f"{message.type}: {message.content}")