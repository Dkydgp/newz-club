import chromadb
from chromadb.utils import embedding_functions

# Connect to existing ChromaDB folder
client = chromadb.PersistentClient(path="chroma_db")

# Embedding function (same as when inserting data)
embedding_fn = embedding_functions.DefaultEmbeddingFunction()

# Open your collection
collection = client.get_or_create_collection(
    name="news_collection",
    embedding_function=embedding_fn
)

# Count documents
count = collection.count()
print("Total documents in ChromaDB:", count)

# Fetch all documents to inspect metadata
data = collection.get(include=["metadatas"], limit=count)

metas = data.get("metadatas", [])
image_count = 0

for meta in metas:
    if meta.get("image"):
        image_count += 1

print("Documents containing image URLs:", image_count)

# Show sample
print("\nSample stored news items:\n")
for i, meta in enumerate(metas[:5]):
    print(f"News {i+1}:")
    print(" Title:", meta.get("title"))
    print(" Source:", meta.get("source"))
    print(" Published:", meta.get("published"))
    print(" Image:", meta.get("image"))
    print()
