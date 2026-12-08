import random
from abc import ABC, abstractmethod

"""
Even after adding invoke method in all runables we still 
keep the old methods of individual components for backword 
compatibility for those users who might still be using old methods.
"""
class Runnables(ABC):
  def __init__(self):
    super().__init__()

  @abstractmethod
  def invoke(self, input_dict: dict):
    raise NotImplementedError("Method 'invoke' needs implementation")

class NakliLLM(Runnables):
  def __init__(self):
    print('LLM created')

  def invoke(self, input_dict: dict):
    response_list = [
        'Delhi is the capital of India',
        'IPL is a cricket league',
        'AI stands for Artificial Intelligence'
    ]

    return {'response': random.choice(response_list)}

  def predict(self, prompt):
    response_list = [
        'Delhi is the capital of India',
        'IPL is a cricket league',
        'AI stands for Artificial Intelligence'
    ]

class NakliPromptTemplate(Runnables):
  def __init__(self, template, input_variables):
    self.template = template
    self.input_variables = input_variables

  def invoke(self, input_dict):
    return self.template.format(**input_dict)
  
  def format(self, input_dict):
    return self.template.format(**input_dict)

class NakliStrOutputParser(Runnables):
  def __init__(self):
    pass

  def invoke(self, input_dict):
    return input_dict["response"]

class RunnableConnector(Runnables):
  def __init__(self, runnable_list: list):
    self.runnable_list = runnable_list

  def invoke(self, input_dict):
    for runnable in self.runnable_list:
      # output of previous runnable (input_dict) is passed as input to next runnable
      input_dict = runnable.invoke(input_dict)  

    return input_dict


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