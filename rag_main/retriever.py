
#this file contains both semantic/vector search and keyword/BM25 search.

from langchain_community.retrievers import BM25Retriever
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter


# ==================================================
# 1. Load the same documents/chunks for BM25
# ==================================================
loader = PyPDFLoader("../documents/sample_company_leave_policy.pdf")
documents = loader.load()

# Add the same metadata as in index.py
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
    persist_directory = './chroma_db',
    embedding_function = embeddings
)

# ==================================================
# 4.  Vector Retriever
# ==================================================

vector_retriever = vectorstore.as_retriever(
    search_kwargs = {
        "k": 2,
        "filter":{
            "department": 'HR',   
        }
        #  "filter": {    when we have to add multipel filtering paramaters
        #     "$and": [                  
        #         {"department" : 'HR'},
        #         {"year" : 2026}
        #     ]
        # }
       
    }
)

# ==================================================
# 5. Keyword search / BM25 Retriever
# ==================================================
filtered_chunks = [
    chunk
    for chunk in chunks
    if chunk.metadata.get("department") == "HR"
]


bm25_retriever = BM25Retriever.from_documents(
    filtered_chunks
)

bm25_retriever.k = 2

question = 'How many annual leave days are provided?'

# ==================================================
# 7. Semantic Search
# ==================================================

vector_docs  = vector_retriever.invoke(question)


# ==================================================
# 8. Keyword Search

bm25_docs = bm25_retriever.invoke(question)

print(f"bm25_docs---> {bm25_docs}")

#hybrid search (Semantic Search + Keyword Search)
def reciprocal_rank_fusion(vector_docs, bm25_docs, k= 60):
    scores = {}
    documents = {}

    #vector result
    for rank, doc in enumerate(vector_docs, start= 1):
        doc_id = doc.page_content
        scores[doc_id]= scores.get(doc_id, 0) + (1 / (k + rank))
        documents[doc_id] = doc

    #BM25 results
    for rank, doc in enumerate(bm25_docs, start = 1):
        doc_id = doc.page_content
        scores[doc_id] = scores.get(doc_id, 0) + (1 / (k + rank))
        documents[doc_id] = doc

    #sort by combined scores
    ranked_ids = sorted(
        scores,
        key= scores.get,
        reverse = True
        )    

    return [
        documents[doc_id]
        for doc_id in ranked_ids
        ]


# ============================================================
# 9. Hybrid Retrieval
# ============================================================

def hybrid_retrieval(question):

    # Semantic search/vector search
    vector_docs = vector_retriever.invoke(
        question
    )

    # Keyword search
    bm25_docs = bm25_retriever.invoke(
        question
    )

    # Combine both
    hybrid_docs = reciprocal_rank_fusion(
        vector_docs,
        bm25_docs
    )

    return hybrid_docs
    