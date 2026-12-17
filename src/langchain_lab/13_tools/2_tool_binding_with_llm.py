from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage


# Step 1 - create a function

def multiply(a, b):
    """Multiply two numbers"""
    return a*b

# Step 2 - add type hints

def multiply(a: int, b:int) -> int:
    """Multiply two numbers"""
    return a*b

# Step 3 - add tool decorator

@tool
def multiply(a: int, b:int) -> int:
    """Multiply two numbers"""
    return a*b

llm = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=1.8
)

llm_with_tools = llm.bind_tools([multiply])
"""
Very important: Here we expect that LLM will come up with the result of below question.
But LLM actually does not run the tool. 
It suggest the tool and input params in the json schema.
The actual execution is handled by langchain or us.


content = {
    "content": "",
    "additional_kwargs": {
        "reasoning_content": "User wants to multiply 5 and 7 using function multiply. We should invoke the function.",
        "tool_calls": [
            {
                "id": "fc_603eaea4-1c1d-4039-a1c9-c5f160c1ba51",
                "function": {
                    "arguments": '{"a":5,"b":7}',
                    "name": "multiply"
                },
                "type": "function"
            }
        ]
    },
    "response_metadata": {
        "token_usage": {
            "completion_tokens": 53,
            "prompt_tokens": 126,
            "total_tokens": 179,
            "completion_time": 0.111343794,
            "completion_tokens_details": {
                "reasoning_tokens": 20
            },
            "prompt_time": 0.006485077,
            "prompt_tokens_details": None,
            "queue_time": 0.253128762,
            "total_time": 0.117828871
        },
        "model_name": "openai/gpt-oss-120b",
        "system_fingerprint": "fp_0708ac49a5",
        "service_tier": "on_demand",
        "finish_reason": "tool_calls",
        "logprobs": None,
        "model_provider": "groq"
    },
    "id": "lc_run--01a282e8-e6f2-72ef-bbaf-82987f8c3c75-0",
    "tool_calls": [
        {
            "name": "multiply",
            "args": {
                "a": 5,
                "b": 7
            },
            "id": "fc_603eaea4-1c1d-4039-a1c9-c5f160c1ba51",
            "type": "tool_call"
        }
    ],
    "invalid_tool_calls": [],
    "usage_metadata": {
        "input_tokens": 126,
        "output_tokens": 53,
        "total_tokens": 179,
        "output_token_details": {
            "reasoning": 20
        }
    }
}

"""
messages = list()
human_message = HumanMessage('multiply 5 and 7')
messages.append(human_message)

ai_message = llm_with_tools.invoke(messages)
messages.append(ai_message)

"""
Now LLM has suggested the tool to call.
We will actually call the tool
"""

# Invoking with result.tools_calls[0] returns a ToolMessage which can be used further.
tool_message = multiply.invoke(ai_message.tool_calls[0])
messages.append(tool_message)

result = llm_with_tools.invoke(messages)

print(result.content)