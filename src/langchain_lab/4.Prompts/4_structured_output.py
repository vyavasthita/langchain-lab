import os
from typing import TypedDict, Annotated, Optional, Literal
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from pydantic import BaseModel, Field


GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")

# Initialize Groq LLM
model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=0.2
)

# class Review(TypedDict):
#     key_themes: Annotated[list[str], "A list of key themes or topics mentioned in the review"]
#     summary: Annotated[str, "A concise summary of the review"]
#     sentiment: Annotated[Literal["pos", "neg"], "The sentiment of the review (positive, negative, or neutral)"]
#     pros: Annotated[Optional[list[str]], "A list of positive aspects mentioned in the review"]
#     cons: Annotated[Optional[list[str]], "A list of negative aspects mentioned in the review"]
#     name: Annotated[Optional[str], "Write the name of the reviewer"]

# Implicit validation using Pydantic
class Review(BaseModel):
    key_themes: Annotated[list[str], "A list of key themes or topics mentioned in the review"]
    summary: str = Field(description="A concise summary of the review")
    sentiment: Annotated[Literal["pos", "neg"], "The sentiment of the review (positive, negative, or neutral)"]
    pros: Annotated[Optional[list[str]], "A list of positive aspects mentioned in the review"]
    cons: Annotated[Optional[list[str]], "A list of negative aspects mentioned in the review"]
    name: Annotated[Optional[str], "Write the name of the reviewer"]

user_review = """I recently upgraded to the Samsung Galaxy S24 Ultra, and I must say, it’s an absolute powerhouse! The Snapdragon 8 Gen 3 processor makes everything lightning fast—whether I’m gaming, multitasking, or editing photos. The 5000mAh battery easily lasts a full day even with heavy use, and the 45W fast charging is a lifesaver.

The S-Pen integration is a gxreat touch for note-taking and quick sketches, though I don't use it often. What really blew me away is the 200MP camera—the night mode is stunning, capturing crisp, vibrant images even in low light. Zooming up to 100x actually works well for distant objects, but anything beyond 30x loses quality.

However, the weight and size make it a bit uncomfortable for one-handed use. Also, Samsung’s One UI still comes with bloatware—why do I need five different Samsung apps for things Google already provides? The $1,300 price tag is also a hard pill to swallow.

Pros:
Insanely powerful processor (great for gaming and productivity)
Stunning 200MP camera with incredible zoom capabilities
Long battery life with fast charging
S-Pen support is unique and useful
                                 
Review by 'Dilip Sharma'
"""

messages = [
    SystemMessage(content="You are a helpful assistant that provides structured summaries and sentiment analysis of user reviews."),
    HumanMessage(content=user_review)
]

structured_model = model.with_structured_output(Review)

# Invoke model
response = structured_model.invoke(messages)
print(response.name)
