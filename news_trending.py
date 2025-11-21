import math
import chromadb
from chromadb.utils import embedding_functions

# ====== Chroma setup ======

def get_collection():
    client = chromadb.PersistentClient(path="chroma_db")
    embedding_fn = embedding_functions.DefaultEmbeddingFunction()

    return client.get_or_create_collection(
        name="news_collection",
        embedding_function=embedding_fn
    )


# ====== Cosine similarity for embeddings ======

def cosine_similarity(vec_a, vec_b):
    if vec_a is None or vec_b is None:
        return 0.0
    if len(vec_a) == 0 or len(vec_b) == 0:
        return 0.0

    dot = sum(x * y for x, y in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(x * x for x in vec_a))
    norm_b = math.sqrt(sum(y * y for y in vec_b))

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return dot / (norm_a * norm_b)


# ====== Trending + Strict Deduplication ======

def get_top_trending_news_embeddings(
    top_k: int = 10,
    similarity_threshold: float = 0.80,
    final_dedupe_sim: float = 0.70,
):
    collection = get_collection()

    total = collection.count()
    if total == 0:
        print("ChromaDB is empty. Run fetch_and_store.py first.")
        return []

    data = collection.get(
        limit=total,
        include=["embeddings", "metadatas", "documents"]
    )

    ids = data["ids"]
    docs = data["documents"]
    metas = data["metadatas"]
    embeddings = data["embeddings"]

    # Step 1 → Clustering using embeddings
    clusters = []

    for i, emb in enumerate(embeddings):
        if emb is None:
            continue

        best_sim = 0
        best_cluster = None

        for cluster in clusters:
            sim = cosine_similarity(emb, cluster["rep_emb"])
            if sim > best_sim:
                best_sim = sim
                best_cluster = cluster

        if best_cluster and best_sim >= similarity_threshold:
            best_cluster["indices"].append(i)
        else:
            clusters.append({
                "indices": [i],
                "rep_idx": i,
                "rep_emb": emb,
            })

    # Step 2 → Ranking clusters
    story_list = []
    for cluster in clusters:
        idxs = cluster["indices"]
        sources = {metas[j].get("source", "") for j in idxs}
        freq = len(sources)

        story_list.append({
            "freq": freq,
            "size": len(idxs),
            "rep_index": cluster["rep_idx"],
        })

    story_list.sort(key=lambda x: (-x["freq"], -x["size"]))

    # Step 3 → Build results with strict deduplication
    results = []
    selected_rep_indices = []

    for story in story_list:
        i = story["rep_index"]
        rep_emb = embeddings[i]

        is_duplicate = False
        for rep_idx in selected_rep_indices:
            if cosine_similarity(rep_emb, embeddings[rep_idx]) >= final_dedupe_sim:
                is_duplicate = True
                break

        if is_duplicate:
            continue

        selected_rep_indices.append(i)

        meta = metas[i] or {}

        # FINAL FIXES → ADD IMAGE + PUBLISHED SAFELY
        results.append({
            "freq": story["freq"],
            "cluster_size": story["size"],
            "id": ids[i],
            "title": meta.get("title", "No Title"),
            "source": meta.get("source", "Unknown"),
            "link": meta.get("link", ""),
            "published": meta.get("published", "No date provided"),
            "content": docs[i],
            "image": meta.get("image", ""),  # <= IMAGE INCLUDED
        })

        if len(results) >= top_k:
            break

    return results


# ====== Debug Run ======

if __name__ == "__main__":
    news = get_top_trending_news_embeddings()
    for idx, item in enumerate(news, 1):
        print(f"{idx}. {item['title']} ({item['source']})")
        print("   Published:", item["published"])
        print("   Image:", item["image"])
        print("   Link:", item["link"])
        print()
