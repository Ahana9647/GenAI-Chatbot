from dotenv import load_dotenv
from langchain_mistralai import MistralAIEmbeddings, ChatMistralAI
from langchain_chroma import Chroma
from langchain_core.messages import HumanMessage

# API Key লোড করা
load_dotenv()

# ---------------------------------
# Step 1 : Embedding Model
# ---------------------------------
embedding_model = MistralAIEmbeddings(
    model="mistral-embed"
)

# ---------------------------------
# Step 2 : Load Existing Chroma DB
# ---------------------------------
vector_db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embedding_model
)

print("Database Loaded Successfully.\n")

# ---------------------------------
# Step 3 : Initialize LLM (Mistral)
# ---------------------------------
llm = ChatMistralAI(
    model="mistral-large-latest",
    temperature=0
)

# ---------------------------------
# Step 4 : Create Retriever
# ---------------------------------
retriever = vector_db.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 3,
        "fetch_k": 10,
        "lambda_mult": 0.5
    }
)

# ---------------------------------
# Step 5 : Ask Question
# ---------------------------------
question = input("Ask your question: ")

# ---------------------------------
# Step 6 : Retrieve Relevant Chunks
# ---------------------------------
relevant_docs = retriever.invoke(question)

print("\nRetrieved Chunks\n")
for i, doc in enumerate(relevant_docs, start=1):
    print("=" * 60)
    print(f"Chunk {i}")
    print("=" * 60)
    print(doc.page_content)
    print()

# ---------------------------------
# Step 7 : Combine Retrieved Chunks
# ---------------------------------
context = "\n\n".join(doc.page_content for doc in relevant_docs)

# ---------------------------------
# Step 8 : Prompt Setup
# ---------------------------------
prompt = f"""
You are an AI assistant.

Answer the question ONLY from the context below.

If the answer is not present, say:
"I could not find the answer in the provided document."

Context:

{context}

Question:

{question}
"""

# ---------------------------------
# Step 9 : LLM Response
# ---------------------------------
response = llm.invoke([
    HumanMessage(content=prompt)
])

print("\n")
print("=" * 70)
print("Answer")
print("=" * 70)
print(response.content)
print("=" * 70)