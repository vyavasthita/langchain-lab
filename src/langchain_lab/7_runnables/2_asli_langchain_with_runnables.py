from importlib import import_module

langchain_base = import_module("langchain_lab.7_runnables.0_asli_langchain_base")
NakliPromptTemplate = langchain_base.NakliPromptTemplate
NakliLLM = langchain_base.NakliLLM
NakliStrOutputParser = langchain_base.NakliStrOutputParser
RunnableConnector = langchain_base.RunnableConnector

if __name__ == '__main__':
  nakli_prompt_template = NakliPromptTemplate(
      template='Write a {length} poem about {topic}',
      input_variables=['length', 'topic']
  )

  nakli_llm = NakliLLM()

  parser = NakliStrOutputParser()

  runnable_connector = RunnableConnector([nakli_prompt_template, nakli_llm, parser])
  result = runnable_connector.invoke({'length':'long','topic':'Sanatan'})

  print(result)