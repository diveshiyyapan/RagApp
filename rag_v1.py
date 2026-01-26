import streamlit as st
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
import google.generativeai as genai
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

#LOAD CONFIGURATION
load_dotenv()
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
genai.configure(api_key=GOOGLE_API_KEY)

st.set_page_config(page_title="Meeting Assistant", layout="centered")
st.title("🎙️ Meeting GenAI Chatbot")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "vector_store" not in st.session_state:
    st.session_state.vector_store = None

#FILE UPLOAD
uploaded_file = st.file_uploader("Upload Meeting Transcript (PDF)", type="pdf")

if uploaded_file and st.session_state.vector_store is None:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.getbuffer())
    
    with st.spinner("Reading and Indexing PDF..."):
        loader = PyPDFLoader("temp.pdf")
        pages = loader.load()
        
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=50)
        chunks = text_splitter.split_documents(pages)

        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        
        st.session_state.vector_store = FAISS.from_documents(chunks, embedding=embeddings)
        
    st.success("PDF Processed Successfully!")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

#CHAT INTERFACE

user_question = st.chat_input("Ask a question about the meeting:")

if user_question:
    st.session_state.messages.append({"role":"user","content":user_question})
    with st.chat_message("user"):
        st.markdown(user_question)

    docs = st.session_state.vector_store.similarity_search(user_question, k=3)
    context_text = "\n\n".join([d.page_content for d in docs])

    conversation_history = " "

    for msg in st.session_state.messages[:-5]:
        conversation_history += f"{msg['role']}:{msg['content']}\n"

    prompt = f"""
    You are a helpful assistant. Answer the question based ONLY on the meeting transcript provided below.Use conversation history to repond to the follow-up questions
    If the answer is not in the transcript, say "I cannot find this in the meeting notes."

    Transcript Context:
    {context_text}

    Conversation History:
    {conversation_history}
    
    Question: {user_question}
    
    Answer:"""
    
    with st.spinner("Gemini is thinking..."):
        llm = genai.GenerativeModel(
            model_name="gemini-2.5-flash",
            generation_config={
                "temperature": 0.3,
                "max_output_tokens": 512
                }
            )
        response = llm.generate_content(prompt)

        st.session_state.messages.append({"role":"Assistant","content":response.text})
        
        with st.chat_message("assistant"):
            st.markdown(response.text)
