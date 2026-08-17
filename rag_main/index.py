#Indexing Phase- Phase 1


from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

#step 1 - load document
loader = PyPDFLoader("../documents/sample_company_leave_policy.pdf")
documents = loader.load()

#adding custom metadata to generated documents for better identification and filtering 
for doc in documents:
    doc.metadata['department'] = 'HR'
    doc.metadata['year'] = "2026"

print(f"document--> {documents}")

#step 2 - split documents using text Splitters to generate chunks 
splitter = RecursiveCharacterTextSplitter(
    chunk_size= 700,
    chunk_overlap= 50
)
chunks = splitter.split_documents(documents)
print(f"Chunks--> {chunks}")

#step 3 - Create embedding model
embeddings = HuggingFaceEmbeddings(
    model_name = "BAAI/bge-small-en-v1.5"
)

#step 4 - Create / persist vector database - #from_documents() does: 1. Create a vector database and 2. Generate vectors of chunks and 3. And store vectors to the database. we are using our local machine's storage as the database storage
vector_db = Chroma.from_documents(
    documents = chunks,
    embedding = embeddings,
    persist_directory = "./chroma_db"

)
print("Documents indexed successfully!")