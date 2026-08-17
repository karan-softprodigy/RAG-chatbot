
#this file contains both semantic/vector search and keyword/BM25 search.

from langchain_community.retrievers import BM25Retriever
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langhchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==================================================
# 1. Load the same documents/chunks for BM25
# ==================================================
loader = PyPDFLoader("../documents/sample_company_leave_policy.pdf")
documents - loader.load()

# Add the same metadata
for doc in documents:
    doc.metadata['department'] = "HR"
    doc.metadata['year'] = '2026'

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 500,
    chunk_overlap = 40
)

chunks = splitter.split_documents(documents)

# ==================================================
# 2. Create Embedding Model
# ==================================================

embeddings = HuggingFaceEmbeddings(
    model = "BAAI/bge-small-en-v1.5"
)

# ==================================================
# 3. Load Chroma Vector Database
# ==================================================
vectorstore = Chroma(
    persist_directory = './Chroma_db'
    embedding_function = embeddings

)

# ==================================================
# 4.  Vector Retriever
# ==================================================

vector_retriever = vectorstore.as_retriever(
    search_kwargs = {
        "k": 2
    }
)

# ==================================================
# 5. Keyword search / BM25 Retriever
# ==================================================

bm25_retriever = BM25Retriever.from_documents(
    chunks
)

bm25_retriever.k = 2

question = 'How many annual leave days are provided?'

# ==================================================
# 7. Semantic Search
# ==================================================

vector_docs  = vector_retriever.invoke(question)

print(f"vector_docs---> {vector_docs}")

# ==================================================
# 8. Keyword Search

bm25_docs = bm25_retriever.invoke(question)

print(f"bm25_docs---> {bm25_docs}")