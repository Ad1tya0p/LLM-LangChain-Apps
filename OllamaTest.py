import os
from dotenv import load_dotenv
import streamlit as st 
from langchain_community.llms import Ollama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. Setup Environment
load_dotenv()
os.environ["LANGCHAIN_PROJECT"] = os.getenv("LANGCHAIN_PROJECT", "default_project")
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY", "")

# 2. Page Setup
st.set_page_config(page_title="My AI App")
st.title(" LangChain + Streamlit")
input_text = st.text_input("What question you have in mind?")

# 3. Define Prompt Template 
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please respond to the question asked properly."),
        ("user", "Question: {question}")
    ]
)

# 4. Initialize LLM and Chain
llm = Ollama(model="gemma:2b")
output_parser = StrOutputParser()
chain = prompt | llm | output_parser

# 5. Execution
if input_text:
    with st.spinner("Thinking..."):
        response = chain.invoke({"question": input_text})
        st.write(response)