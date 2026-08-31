#Retrieving Phase- Phase 2

# from langchain_huggingface import HuggingFaceEmbeddings
# from langchain_chroma import Chroma
# from langchaon_core.runnables import RunnablePassthrough
# from langchian_community.retrievers import BM25Retriever

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from reranked_retriever import retrieve_and_rerank

from langchain_core.runnables import RunnablePassthrough, RunnableLambda


#1. Create embedding model - it should be the same model as phase 1
# embeddings = HuggingFaceEmbeddings(
#     model_name = "BAAI/bge-small-en-v1.5"
# )

#2. Connect to existing Chroma database
# vector_store = Chroma(
#     persist_directory = "./chroma_db",
#     embedding_function = embeddings
# )

#3. Create Retriever - a retriever to fetch relevant documents/chunks from the vector database.

# Three Strategies for retrieval:-
# 1. Similarity Search - "Give me the chunks most similar to my question. Best for general semantic questions."
# 2. MMR search - "Give me chunks that are relevant to my question but aren't unnecessarily repetitive. Useful when retrieved results are repetitive."
# 3. Hybrid Search - Semantic Search + Keyword Search - Useful when we need both: semantic understanding & exact terms/identifiers

# 1.a. Reranking- Reranking is a separate step that can be applied after retrieving candidates.

# Note:You don't use all of above these automatically. The correct choice depends on the documents and the types of questions users ask.

# Simple FAQ
#    → Similarity Search may be enough

# Large handbook with repetitive sections
#    → MMR can help

# Technical documentation with error codes
#    → Hybrid Search can help

# Large knowledge base requiring high precision
#    → Retrieval + Reranking can help

# retriever = vector_store.as_retriever(
#     # search_type="mmr", #Maximum Marginal Relevance(MMR)
#     search_kwargs = {
#         "k": 3, #the top 3 matching or closest chunks will be returned
#         # "fetch_k": 10
#         # "filter": {
#         #     "year": 2026  #Now we're  saying: Search for relevant chunks, but only from documents where year is 2026 in metadata.(Single filter parameter)
#         # }
#             # OR
#         "filter": {
#             "$and": [                 # when we have to add multipel filtering paramaters
#                 {"department" : 'HR'},
#                 {"year" : 2026}
#             ]
#         }
       
#     }  
# )


#5. Create Prompt Template:-
#Two ways to generate prompt templates- 1. from_template() 2. from_messages()
#from_template() -> One prompt/message
#from_messages() -> Multiple messages + roles. This is often useful because we can clearly separate system instructions from the user question + retrieved context.

# prompt = ChatPromptTemplate.from_template(
#     """
#    You are a helpful document assistant.
#    Answer the question using only the provided context.
#    If the answer cannot be found in the context,
#    say that you don't know based on the provided documents.

#     Context: 
#     {context}
#     Question: 
#     {question}

#     """
# )   
# prompt = ChatPromptTemplate.from_messages([
#    (
#     "system", 
#     """You are a helpful assistant. 
#     Answer the question using only the provided context. 
#     If the answer cannot be found in the context, say that you don't know based on the provided documents.

#     Context: 
#     {context}"""
#     ),
#    (
#     "human",
#     "Question: {question}"
#    )
#  ])  

#6. Create LLM
# llm = ChatOllama(
#     model = "gemma3:4b"
# )

# "format_docs" function extracting the text content from chunks retrieved by retriever and combining from text content together.
#"\n\n".join(...) Combines those pieces together with blank lines.

# def format_docs(docs):   
#     return "\n\n".join(
#         doc.page_content  #doc.page_content Extracts the text from each Document:
#         for doc in docs
#     )

#7. Send context + question to LLM
# chain = prompt | llm | StrOutputParser()
    # OR
# chain = (
#     {
#         "context": retriever | format_docs,
#         "question": RunnablePassthrough()
#     }
#     | prompt | llm | StrOutputParser()

# )


# . Interactive Chat

# print("RAG Assistant")
# print("Ask questions about your documents.")
# print("Type 'exit' to quit.\n")


# while True:

#     question = input("You: ")

#     if question.lower() == "exit":
#         print("Goodbye!")
#         break

#     # Retrieve relevant documents
#     retrieved_docs = retriever.invoke(question)

    # Convert documents into context or Extracting the Text
    # context = "\n\n".join(
    #     doc.page_content            #doc.page_content Extracts the text from each Document:
    #     for doc in retrieved_docs   #retrieved_docs conatains Document 1 Document 2 Document 3 etc
    # )

    #"\n\n".join(...) Combines those pieces together with blank lines.

    # Generate answer
    # answer = chain.invoke({
    #     "context": context,
    #     "question": question
    # })
            # or
    # response = chain.invoke(question)

    # print(f"\nAI: {answer}\n")

# ============================Production level code of chat.py=================================================================================
# 1. Create LLM

llm = ChatOllama(
    model = "gemma3:4b"
) 

parser = StrOutputParser()

# Main RAG Prompt
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """You are a helpful assistant.
        Answer the question using only the provided context.

        If the answer cannot be found in the context,
        say that you don't know based on the provided documents.

        Do not use outside knowledge.

        <context>
        {context}
        </context>
        """
    ),
    (
        "human",
        "{question}"

    )
])

# Function to Retrieve + Rerank + Create Context
def get_context(question):
    # Retrieve + Rerank
    docs = retrieve_and_rerank(question)

    # Take Top Documents # get elements of 0 and 1 index
    top_docs = docs[:2] 

    # Create context for llm
    context = "\n\n".join(
    doc.page_content
    for doc in top_docs
    )
    return context  

# # 6. Create LLM Chain
# chain = prompt | llm | parser    

chain = (                                    #--> production level code of chain
    {
    "context": RunnableLambda(get_context),
    "question": RunnablePassthrough()
    } | prompt | llm | parser

)    

chat_history = []
MAX_HISTORY = 4

def format_history(history):
    return "\n".join(
        f"{role}: {message}"
        for role, message in history
    )


 # Question Rewriting Prompt
rewrite_prompt = ChatPromptTemplate.from_template(
    """
    Given the conversation history and the latest question,
    rewrite the latest question as a standalone question.

    If the latest question is already clear and standalone,
    return it unchanged.

    Do not answer the question.

    Conversation history:
    {history}

    Latest question:
    {question}

    Standalone question:

    """
)    

# Rewriting Chain
rewrite_chain = (
    rewrite_prompt | llm | parser
)

# ============================================================
#  Interactive Chat
# ============================================================
 
while True:
    question = input("You: ")
    if question.lower() == "exit":
        print('Goodbye!')
        break

    print('Loading...')

    standalone_question = rewrite_chain.invoke({
        "history": format_history(chat_history),
        "question": question
    })

    print("Standalone question:", standalone_question)

    
    #7.  Run RAG
    response = chain.invoke(standalone_question)
    print(f"Answer: {response}")


    # Save conversation history
    chat_history.append(("human", question))
    chat_history.append(("ai", response))
    chat_history = chat_history[-MAX_HISTORY:]

    print("chat_history", chat_history)