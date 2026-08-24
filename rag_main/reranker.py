from sentence_transformers import CrossEncoder

#create reranker
reranker = CrossEncoder(
    "BAAI/bge-reranker-base"
)
question = "How many annual leave days are provided?"

documents = [
    "Annual / Earned Leave: 18 days/year.",
    "Sick Leave: 10 days/year.",
    "Employees should obtain manager approval before taking planned leave.",
    "Public Holidays are according to the company calendar."
]

#create question-document pairs
pairs = [
    [question, document]
    for document in documents
]
print("pairs", pairs)

# output:-
# [
#     [
#         "How many annual leave days are provided?",
#         "Annual / Earned Leave: 18 days/year."
#     ],

#     [
#         "How many annual leave days are provided?",
#         "Sick Leave: 10 days/year."
#     ],

#     [
#         "How many annual leave days are provided?",
#         "Employees should obtain manager approval before taking planned leave."
#     ],

#     [
#         "How many annual leave days are provided?",
#         "Public Holidays are according to the company calendar."
#     ]
# ]

#get relevance scores- Send pairs to the reranker
scores = reranker.predict(pairs)

print("scores--->", scores)

# Combine documents with their scores - zip() combines them - documents & scores
results = list(zip(documents, scores))
print('resulst', results)
# Output-
# [
#     (document1, 7.8),
#     (document2, 1.2),
#     (document3, 0.8),
#     (document4, 0.3)
# ]

# Sort by score
results.sort(
    key=lambda x: x[1],
    reverse=True   # reverse=True -> "Highest score first."
)


print("\n===== RERANKED RESULTS =====")

for document, score in results:

    print("\nScore:", score)
    print("Document:", document)