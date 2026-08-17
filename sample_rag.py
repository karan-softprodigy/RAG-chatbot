from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Step 1- Load the PDF file
loader = PyPDFLoader("documents/sample_company_leave_policy.pdf")
documents = loader.load()
print(f"Loaded {len(documents)} documents")

# Step 2- Split the documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size = 600,
    chunk_overlap = 100
)

chunks = text_splitter.split_documents(documents)
print(f"Split into {len(chunks)} chunks")

# Step 3- Create Embedding Model
embeddings_model = HuggingFaceEmbeddings(
    model_name = "BAAI/bge-small-en-v1.5"
)

# Step 4- Create Chroma Vector Database and add the documents to the database.
vector_db = Chroma.from_documents( #from_documents() does: 1. Create a vector database and 2. Generate vectors of chunks and 3. Add store vectors to the database.
    documents = chunks,
    embedding = embeddings_model
)

print(f"VECTOR_DB {vector_db}")

# Step 5- Create a retriever to fetch relevant documents from the vector database.
retriever = vector_db.as_retriever(
    search_kwargs = {"k": 3} #the top 3 matching chunks will be returned or we can say top 3 closest matching vectors will be returned
)

# Step 6- Create LLM model
llm = ChatOllama(
    model = "gemma3:4b"
)

# Step 7- Create Prompt Template
prompt_template = ChatPromptTemplate.from_template(
    """
    Answer the question ONLY using the context below.
    Context: {context}
    Question: {question}

    """
)
print(f"prompt_template ---> {prompt_template}")

#Step 8- Retrieve Relevant Chunks from the vector database.
# Suppose the user asks - 
question = "Do leaves gets carry forwarded?"
retrieved_chunks = retriever.invoke(question)

print(f"retrieved_chunks--- {retrieved_chunks}")

#Step 9- Convert Documents into Text - The LLM cannot read Python objects. It needs plain text. So we combine all retrieved chunks.
context = "\n\n".join(
    doc.page_content   #The LLM expects text, so we need to extract page_content.
    for doc in retrieved_chunks
)

#10 - Run the LLM
parser = StrOutputParser()

chain = prompt_template | llm | parser

answer = chain.invoke({
    "context": context,
    "question": question 

})

#Print the result:
print(f"ANswer----{answer}")