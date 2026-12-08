"""
The earlier problem with LLM Chain where different components were 
not standard and each component had different methods.

In this below example, we can use LLM chain for single LLM call but
if we need multiple prompts and llm calls then below approach is not suitable.

This is exactly how the langchain initially implemented components for diffent use cases.

To solve this we need to use Runnables.
"""
import random

class NakliLLM:
  def __init__(self):
    print('LLM created')

  def predict(self, prompt):

    response_list = [
        'Delhi is the capital of India',
        'IPL is a cricket league',
        'AI stands for Artificial Intelligence'
    ]

    return {'response': random.choice(response_list)}

class NakliPromptTemplate:
  def __init__(self, template, input_variables):
    self.template = template
    self.input_variables = input_variables

  def format(self, input_dict):
    return self.template.format(**input_dict)

class NakliLLMChain:
  def __init__(self, llm, prompt):
    self.llm = llm
    self.prompt = prompt

  def run(self, input_dict):
    formatted_prompt = nakli_prompt_template.format(input_dict)
    result = nakli_llm.predict(formatted_prompt)

    return result['response']


if __name__ == '__main__':
  nakli_prompt_template = NakliPromptTemplate(
      template='Write a {length} poem about {topic}',
      input_variables=['length', 'topic']
  )

  formatted_prompt = nakli_prompt_template.format({'length':'short','topic':'Bharat'})
  print(formatted_prompt)

  nakli_llm = NakliLLM()
  result = nakli_llm.predict(formatted_prompt)

  chain = NakliLLMChain(nakli_llm, nakli_prompt_template)
  result = chain.run({'length':'short','topic':'Bharat'})
  print(result)