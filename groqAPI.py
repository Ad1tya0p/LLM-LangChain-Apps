import os
import streamlit as st
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Setup Environment
load_dotenv()

# LangChain Tracing (LangSmith) Configuration
os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_API_KEY"] = st.secrets.get("LANGCHAIN_API_KEY", os.getenv("LANGCHAIN_API_KEY", ""))
os.environ["LANGCHAIN_PROJECT"] = st.secrets.get("LANGCHAIN_PROJECT", os.getenv("LANGCHAIN_PROJECT", "Aditya_Groq_App"))

#  Streamlit Page Setup
st.set_page_config(page_title="Aditya's AI Assistant", page_icon="🚀")
st.title("LangChain + Groq API")
st.caption("Ask questions to Llama-3.1 and monitor performance via LangSmith")

# User Input
input_text = st.text_input("What would you like to ask?")

# Prompt Template
prompt = ChatPromptTemplate.from_messages([
    ("system", "you are a helpful assistant. Please respond clearly and accurately."),
    ("user", "Question: {question}")
])

# Initialize Model

groq_api_key = st.secrets.get("GROQ_API_KEY", os.getenv("GROQ_API_KEY", ""))

if groq_api_key:
    # High-speed inference model
    llm = ChatGroq(
        model="llama-3.1-8b-instant", 
        groq_api_key=groq_api_key,
        temperature=0.7
    )

    # Initialize Output Parser
    output_parser = StrOutputParser()

    # Create LCEL Chain
    chain = prompt | llm | output_parser

    # Execution Logic
    if input_text:
        with st.spinner("Analyzing and Tracing..."):
            try:
                # Traces are automatically sent to your 'Aditya_Groq_App' project
                response = chain.invoke({"question": input_text})
                st.write(response)
            except Exception as e:
                st.error(f"Error during Execution: {e}")
else:
    st.warning("Please ensure your GROQ_API_KEY is set in your .env file or Streamlit Secrets.")