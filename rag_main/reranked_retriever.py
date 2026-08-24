from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sentence_transformers import CrossEncoder


# ==================================================
# 1. Load documents
# ==================================================

loader = PyPDFLoader(
    "../documents/sample_company_leave_policy.pdf"
)

documents = loader.load()


# ==================================================
# 2. Split documents into chunks
# ==================================================

splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=50
)

chunks = splitter.split_documents(documents)


# ==================================================
# 3. Create embedding model
# ==================================================

embeddings = HuggingFaceEmbeddings(
    model="BAAI/bge-small-en-v1.5"
)


# ==================================================
# 4. Load Chroma DB
# ==================================================

vectorstore = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)


# ==================================================
# 5. Vector Retriever
# ==================================================

vector_retriever = vectorstore.as_retriever(
    search_kwargs={
        "k": 2
    }
)


# ==================================================
# 6. BM25 Retriever
# ==================================================

bm25_retriever = BM25Retriever.from_documents(
    chunks
)

bm25_retriever.k = 2


# ==================================================
# 7. Create CrossEncoder reranker
# ==================================================

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L2-v2"
)


# ==================================================
# 8. Reciprocal Rank Fusion
# ==================================================

def reciprocal_rank_fusion(
    vector_docs,
    bm25_docs,
    k=60
):

    scores = {}
    documents_map = {}


    # Vector search results
    for rank, doc in enumerate(
        vector_docs,
        start=1
    ):

        doc_id = doc.page_content

        scores[doc_id] = (
            scores.get(doc_id, 0)
            + 1 / (k + rank)
        )

        documents_map[doc_id] = doc


    # BM25 results
    for rank, doc in enumerate(
        bm25_docs,
        start=1
    ):

        doc_id = doc.page_content

        scores[doc_id] = (
            scores.get(doc_id, 0)
            + 1 / (k + rank)
        )

        documents_map[doc_id] = doc


    # Sort by RRF score
    ranked_ids = sorted(
        scores,
        key=scores.get,
        reverse=True
    )


    return [
        documents_map[doc_id]
        for doc_id in ranked_ids
    ]


# ==================================================
# 9. Hybrid Retrieval
# ==================================================

def hybrid_retrieval(question):

    vector_docs = vector_retriever.invoke(
        question
    )

    # print(f"vector docs length-- > {len(vector_docs)}")

    bm25_docs = bm25_retriever.invoke(
        question
    )
    # print(f"bm25_docs  length-- > {len(bm25_docs)}")

    rrf_docs = reciprocal_rank_fusion(
        vector_docs,
        bm25_docs
    )
    # print(f"rrf_docs length-- > {len(rrf_docs)}")

    return rrf_docs




# ==================================================
# 10. Rerank documents
# ==================================================

def rerank_documents(
    question,
    documents
):

    pairs = [
        [question, doc.page_content]
        for doc in documents
    ]


    scores = reranker.predict(
        pairs
    )


    results = list(
        zip(
            documents,
            scores
        )
    )


    results.sort(
        key=lambda x: x[1],
        reverse=True
    )


    return [
        doc
        for doc, score in results
    ]


# ==================================================
# 11. Complete Retrieval + Reranking
# ==================================================

def retrieve_and_rerank(question):

    candidates = hybrid_retrieval(
        question
    )

    reranked_docs = rerank_documents(
        question,
        candidates
    )

    return reranked_docs


# ==================================================
# 12. Testing
# ==================================================

# question = (
#     "How many sick leave days are provided?"
# )


# docs = retrieve_and_rerank(
#     question
# )


# print("\n========== FINAL RANKING ==========")


# for rank, doc in enumerate(
#     docs,
#     start=1
# ):

# print(f"\nRank: {rank}")
# print("--------------------")
# print(doc.page_content)