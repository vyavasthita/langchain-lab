import os
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")

# Initialize Groq LLM
model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2
)

chat_history = [SystemMessage(content="You are a helpful assistant that translates English to Hindi.")]

while True:
    user_input = input("You: ")
    
    if user_input.lower() == 'exit':
        break

    chat_history.append(HumanMessage(content=user_input))

    # Invoke model
    response = model.invoke(chat_history)
    print(f"AI: {response.content}")
    chat_history.append(AIMessage(content=response.content))

print(chat_history)