from sentence_transformers import CrossEncoder
from retriever import hybrid_retrieval


# ============================================================
# 1. Create Re-ranker
# ============================================================

reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L2-v2"
)


# ============================================================
# 2. Retrieve + Rerank
# ============================================================

def retrieve_and_rerank(question):

    # --------------------------------------------------------
    # Step 1: Hybrid Retrieval
    # --------------------------------------------------------
    candidates = hybrid_retrieval(question)


    # --------------------------------------------------------
    # Step 2: Create question-document pairs
    # --------------------------------------------------------
    pairs = [
        [question, doc.page_content]
        for doc in candidates
    ]


    # --------------------------------------------------------
    # Step 3: Get reranker scores
    # --------------------------------------------------------
    scores = reranker.predict(pairs)


    # --------------------------------------------------------
    # Step 4: Combine documents + scores
    # --------------------------------------------------------
    results = list(
        zip(candidates, scores)
    )


    # --------------------------------------------------------
    # Step 5: Sort by reranker score
    # --------------------------------------------------------
    results.sort(
        key=lambda x: x[1],
        reverse=True
    )


    # --------------------------------------------------------
    # Step 6: Return documents only
    # --------------------------------------------------------
    return [
        doc
        for doc, score in results
    ]