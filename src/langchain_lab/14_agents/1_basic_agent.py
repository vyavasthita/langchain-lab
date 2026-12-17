from langchain_classic.agents import create_react_agent, AgentExecutor
from langchain_classic import hub
from langchain_community.tools import DuckDuckGoSearchRun
from langchain_groq import ChatGroq


llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=1.8
)

search_tool = DuckDuckGoSearchRun()

# Step 2: Pull the ReAct prompt from LangChain Hub
prompt = hub.pull(
    "hwchase17/react",
    dangerously_pull_public_prompt=True
)

# Step 3: Create the ReAct agent manually with the pulled prompt
agent = create_react_agent(
    llm=llm,
    tools=[search_tool],
    prompt=prompt
)

# Step 4: Wrap it with AgentExecutor
agent_executor = AgentExecutor(
    agent=agent,
    tools=[search_tool],
    verbose=True
)

# Step 5: Invoke
response = agent_executor.invoke({"input": "Find the capital of Madhya Pradesh."})
print(response)