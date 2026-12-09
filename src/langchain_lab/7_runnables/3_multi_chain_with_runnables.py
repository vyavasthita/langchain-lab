from importlib import import_module

langchain_base = import_module("langchain_lab.7_runnables.0_asli_langchain_base")
NakliPromptTemplate = langchain_base.NakliPromptTemplate
NakliLLM = langchain_base.NakliLLM
NakliStrOutputParser = langchain_base.NakliStrOutputParser
RunnableConnector = langchain_base.RunnableConnector


if __name__ == '__main__':
  nakli_prompt_template_1 = NakliPromptTemplate(
      template='Create a joke on the {topic}',
      input_variables=['topic']
  )

  nakli_prompt_template_2 = NakliPromptTemplate(
      template='Explain the following joke \n {response}',
      input_variables=['response']
  )

  nakli_llm = NakliLLM()

  parser = NakliStrOutputParser()

  chain_1 = RunnableConnector([nakli_prompt_template_1, nakli_llm])

  chain_2 = RunnableConnector([nakli_prompt_template_2, nakli_llm, parser])

  final_chain = RunnableConnector([chain_1, chain_2])
  result = final_chain.invoke({'topic':'bollywood'})

  print(result)