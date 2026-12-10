"""
With runnable parallel we use first chain to generate a detailed report
and passed it on to second chain. Then second chain did a summary of it
and printed it.

But if we have a requirement of also using the detailed report output then 
here we can use a passthrough runnable also to use the detailed report.
"""
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence, RunnableParallel, RunnablePassthrough, RunnableBranch, RunnableLambda


GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")


prompt_1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"]
)

prompt_2 = PromptTemplate(
    template="Summarize the following text \n {text}",
    input_variables=["text"]
)

# Initialize Groq LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2
)

parser = StrOutputParser()

detailed_report_chain = RunnableSequence(prompt_1, llm, parser)

branch_chain = RunnableBranch(
    (lambda x: len(x.split()) > 300, RunnableSequence(prompt_2, llm, parser)),
    RunnablePassthrough()
)

final_chain = RunnableSequence(detailed_report_chain, branch_chain)

result = final_chain.invoke({'topic': "Shakti Chalan Kriya"})

print(result)
