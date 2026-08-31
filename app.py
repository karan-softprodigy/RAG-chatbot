# from dotenv import load_dotenv 
# ^^ Load environment variables from .env file

# from langchain_openai import ChatOpenAI
# ^^ It is a LangChain wrapper around OpenAI's Chat Completion API

from langchain_ollama import ChatOllama

import helpers.date_helper
import helpers.file_helper
import helpers.string_helper
import helpers.validation_helper
# ^^ It is a LangChain wrapper around Ollama's Chat Completion API
from langchain_core.prompts import PromptTemplate
# ^^ This imports LangChain's Prompt Template class.

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser  
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma

# load_dotenv()  # Load environment variables from .env file

#creating model
llm = ChatOllama(
    model='gemma3:4b'
)

splitters = RecursiveCharacterTextSplitter(
  chunk_size= 100,
  chunk_overlap= 20,
 )

chunks = splitter.split_documents('documents.txt')  # Split the documents into smaller chunks for processing.

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

vector = embeddings.embed_query("Some text to embed") #[ 0.12, -0.08, 0.34, ...]  # This is a vector representation of the input text.
vector = embeddings.embed_documents(["Some text to embed"]) # [[ 0.12, -0.08, 0.34, ...], [ 0.45, -0.22, 0.11, ...], ...]  # This is a list of vector representations for each input document.

# Creating a Vector Database
vector_store = Chroma(
    collection_name= "company_docs",
    embedding_function = embeddings
)
vector_store.add_documents(chunks)

# Create a retriever to fetch relevant documents from the vector store.
retriever = vector_store.asRetriever(search_kwargs={"k": 2})  #Now only the top 2 matching chunks will be returned. because we set k=2. You can adjust this number based on your needs. Too large value may return irrelevant documents, while too small a value may miss important context.

results = retriever.invoke("What is the company's mission statement?")  # Retrieve relevant documents based on the user query.


# prompt_template = PromptTemplate.from_template("Explain {topic} in simple words.")
prompt_template = ChatPromptTemplate.from_messages([
    (
        "system",
        "You are a helpful assistant."
    ),
    (
        "human",
        "Explain {topic} in simple words."
    )
])

# prompt = prompt_template.invoke({"topic": "quantum computing"})
# response = llm.invoke(prompt)
parser = StrOutputParser()
# result = parser.invoke(response)

chain = prompt_template | llm | parser
response = chain.invoke({"topic": "quantum computing"})

print(response)