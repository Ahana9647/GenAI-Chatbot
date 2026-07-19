import chainlit as cl
from langchain_chroma import Chroma
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv


load_dotenv()


@cl.on_chat_start
async def start():
    
    embeddings = MistralAIEmbeddings(model="mistral-embed")
    vector_db = Chroma(persist_directory="chroma_db", embedding_function=embeddings)
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})
    llm = ChatMistralAI(model="mistral-large-latest")
    
    
    cl.user_session.set("retriever", retriever)
    cl.user_session.set("llm", llm)
    
    
    await cl.Message(content="📚 **GRU Study Chatbot-এ স্বাগতম!** আপনার পিডিএফ নিয়ে যেকোনো প্রশ্ন করতে পারেন।").send()


@cl.on_message
async def main(message: cl.Message):
    
    retriever = cl.user_session.get("retriever")
    llm = cl.user_session.get("llm")
    
    query = message.content
    
    
    relevant_docs = retriever.invoke(query)
    
    
    text_elements = []
    context_chunks = []
    
    for i, doc in enumerate(relevant_docs):
        chunk_name = f"Chunk {i+1}"
        context_chunks.append(doc.page_content)
        
        text_elements.append(
            cl.Text(content=doc.page_content, name=chunk_name, display="inline")
        )
    
    
    context = "\n\n".join(context_chunks)
    prompt = f"""You are an AI assistant. Answer the question ONLY from the context below.
    If the answer is not present, say: "I could not find the answer in the provided document."
    
    Context:
    {context}
    
    Question:
    {query}"""
    
    
    response = llm.invoke([HumanMessage(content=prompt)])
    
   
    await cl.Message(
        content=response.content,
        elements=text_elements
    ).send()