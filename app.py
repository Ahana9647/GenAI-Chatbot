import streamlit as st
import datetime
from langchain_chroma import Chroma
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

# 1. Page Configuration
st.set_page_config(page_title="GRU AI Chatbot", page_icon="🤖")

# Custom CSS for Violet & Blue Gradient Theme
st.markdown("""
    <style>
    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #6a11cb 0%, #2575fc 100%);
        color: white;
    }
    [data-testid="stSidebar"] * {
        color: white !important;
    }
    /* Main title styling */
    h1 {
        color: #4b0082;
        text-align: center;
    }
    /* Button styling */
    div.stButton > button {
        background: linear-gradient(90deg, #6a11cb, #2575fc);
        color: white;
        border: none;
    }
    </style>
""", unsafe_allow_html=True)

load_dotenv()

# 2. Sidebar with Metrics
with st.sidebar:
    st.title("📌 Project Details")
    st.metric(label="Retrieved Chunks (k)", value="3")
    st.metric(label="Vector DB Status", value="Connected")
    st.write("---")
    st.info("This AI Chatbot uses RAG to find precise answers from your PDF.")

# Main Screen Header
st.title("📚 GRU Study Chatbot")
st.image("https://images.unsplash.com/photo-1620712943543-bcc4688e7485?w=500", use_container_width=True)

# 3. Quick Action Buttons
st.markdown("### ⚡ Quick Questions:")
col1, col2 = st.columns(2)
with col1:
    btn1 = st.button("What is GRU?")
with col2:
    btn2 = st.button("Compare LSTM and GRU")

query = st.text_input("Or ask your own question:")

if btn1: query = "What is GRU?"
elif btn2: query = "Compare LSTM and GRU"

if query:
    with st.chat_message("user"):
        st.write(query)
        st.caption(f"⏱️ {datetime.datetime.now().strftime('%H:%M:%S')}")
        
    with st.spinner("🤖 AI is thinking..."):
        embeddings = MistralAIEmbeddings(model="mistral-embed")
        vector_db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
        retriever = vector_db.as_retriever(search_kwargs={"k": 3})
        llm = ChatMistralAI(model="mistral-large-latest")
        
        relevant_docs = retriever.invoke(query)
        context = "\n\n".join([doc.page_content for doc in relevant_docs])
        
        prompt = f"Answer from this context: {context}\n\nQuestion: {query}"
        response = llm.invoke([HumanMessage(content=prompt)])
    
    st.success("✅ Answer generated!")
    st.balloons()
    
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(response.content)
    
    st.write("---")
    st.markdown("### 📄 Source References:")
    for i, doc in enumerate(relevant_docs):
        with st.expander(f"🔍 Source {i+1}"):
            st.write(doc.page_content)

st.markdown("<p style='text-align: center; color: gray;'>🚀 Developed for GRU Study Presentation | © 2026</p>", unsafe_allow_html=True)

