from multi_query import multi_query_retrieval

question = "What is sick leave policy?"

docs = multi_query_retrieval(question)

print("\n===== GENERATED QUERIES =====")


for i, doc in enumerate(docs, start=1):
    print(f"{i}. {doc}")
    print(doc.page_content)