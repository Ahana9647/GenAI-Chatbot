"""
build_db.py

Purpose:
1. Load the PDF
2. Split it into chunks
3. Convert every chunk into an embedding
4. Store the embeddings inside ChromaDB

Run this file only once.
Do NOT run it every time you ask a question.
"""

from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_mistralai import MistralAIEmbeddings
from langchain_chroma import Chroma

# Load API key
load_dotenv()

# ---------------------------------
# Step 1 : Load PDF
# ---------------------------------

loader = PyPDFLoader("GRU Study.pdf")
documents = loader.load()

print(f"Loaded {len(documents)} pages.")

# ---------------------------------
# Step 2 : Split PDF
# ---------------------------------

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = splitter.split_documents(documents)

print(f"Created {len(chunks)} chunks.")

# ---------------------------------
# Step 3 : Embedding Model
# ---------------------------------

embedding_model = MistralAIEmbeddings(
    model="mistral-embed"
)

# ---------------------------------
# Step 4 : Store in Chroma
# ---------------------------------

vector_db = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    persist_directory="./chroma_db"
)

print("\nVector Database Created Successfully!")