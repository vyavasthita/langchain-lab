from pyexpat import model

import streamlit as st
import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate,load_prompt


GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "sk-XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX")

st.header("Researcher")

paper_input = st.selectbox( "Select Research Paper Name", ["Attention Is All You Need", "BERT: Pre-training of Deep Bidirectional Transformers", "GPT-3: Language Models are Few-Shot Learners", "Diffusion Models Beat GANs on Image Synthesis"] )

style_input = st.selectbox( "Select Explanation Style", ["Beginner-Friendly", "Technical", "Code-Oriented", "Mathematical"] ) 

length_input = st.selectbox( "Select Explanation Length", ["Short (1-2 paragraphs)", "Medium (3-5 paragraphs)", "Long (detailed explanation)"] )

template_loaded = load_prompt('src/langchain_lab/4.Prompts/template.json')

template = PromptTemplate(
    template=template_loaded.template,
    input_variables=template_loaded.input_variables,
    validate_template=template_loaded.validate_template
)

# Initialize Groq LLM
model = ChatGroq(
    model="openai/gpt-oss-120b",
    temperature=1.8
)

if st.button("Summarize"):
    chain = template | model
    response = chain.invoke({
        "paper_input": paper_input,
        "style_input": style_input,
        "length_input": length_input
    })
    st.write(f"Response: {response.content}")


