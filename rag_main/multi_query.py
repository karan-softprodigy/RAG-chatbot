#Why Multi-Query?
#A single question can be interpreted in different ways by an embedding model. A single search might not retrieve the best chunk. We can ask the LLM to generate several variations.

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from retriever import vector_retriever, bm25_retriever, reciprocal_rank_fusion

from sentence_transformers import CrossEncoder

#create llm
llm = ChatOllama(
    model = "gemma3:4b"
)

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L2-v2"
)

def rerank_documents(question, docs):
    pairs = [
        [question, doc.page_content]
        for doc in docs
    ]

    scores = reranker.predict(pairs)

    results = list(zip(docs, scores))

    results.sort(
        key=lambda x: x[1],
        reverse= True
    )

    return [doc for doc, score in results]

# ==================================================
# 2. Prompt for generating multiple queries

prompt = ChatPromptTemplate.from_template(
    """
    You are helping a document retrieval system.

    Generate 3 different search queries for the user's question.

    Each query should express the same information need
    using different wording.

    Return ONLY the queries, one query per line.

    User question:
    {question}
    """
)

def remove_duplicates(docs):
    unique_docs = {}
    for doc in docs:
        doc_id = doc.page_content

        if doc_id not in unique_docs:
            unique_docs[doc_id] = doc

    return list(unique_docs.values())   


# ==================================================
# 3. Query generation chain

query_generation_chain = (
    prompt | llm | StrOutputParser()
)

# ==================================================
# 4. Generate queries

def generate_queries(question):
    result = query_generation_chain.invoke({
        "question": question
    })

    queries = [
        query.strip()
        for query in result.split("\n")
        if query.strip()
    ]

    return queries

# ==================================================
# 5. Multi-Query Retrieval

def multi_query_retrieval(question):
    queries = generate_queries(question)

    for i, query in enumerate(queries, start=1):
        print(f"{i}. {query}")
    
    all_vector_docs = []
    all_bm25_docs = []

    #Retrieve documents for every generated query
    for query in queries:
        # vector_docs = vector_retriever.invoke(query)
        # bm25_docs = bm25_retriever.invoke(query)

        all_vector_docs.extend(
             vector_retriever.invoke(query)
        )
        all_bm25_docs.extend(
            bm25_retriever.invoke(query)
        )

    # Remove duplicates
    all_vector_docs = remove_duplicates(all_vector_docs)
    all_bm25_docs = remove_duplicates(all_bm25_docs)

    #RRF
    hybrid_docs = reciprocal_rank_fusion(
        all_vector_docs,
        all_bm25_docs
    )

    # Re-ranking
    final_docs = rerank_documents(
        question,
        hybrid_docs
    )

    return final_docs
