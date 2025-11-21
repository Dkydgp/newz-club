import feedparser
import chromadb
from chromadb.utils import embedding_functions
import re
import requests
from bs4 import BeautifulSoup

# =========================================
#  NEWS SOURCES
# =========================================
NEWS_SOURCES = {
    "Times Of India": "https://timesofindia.indiatimes.com/rssfeedstopstories.cms",
    "Economic Times": "https://economictimes.indiatimes.com/news/business/rssfeeds/1715249553.cms",
    "India Today": "https://www.indiatoday.in/rss/home",
    "NDTV": "https://feeds.feedburner.com/ndtvnews-top-stories",
    "News18": "https://www.news18.com/rss/india.xml",
}


# =========================================
#  IMAGE EXTRACTOR — WITH OpenGraph FALLBACK
# =========================================
def extract_image(entry):
    # 1. Check RSS media fields
    if "media_content" in entry and entry.media_content:
        url = entry.media_content[0].get("url")
        if url:
            return url

    if "media_thumbnail" in entry and entry.media_thumbnail:
        url = entry.media_thumbnail[0].get("url")
        if url:
            return url

    # 2. Extract from <img> tag in summary
    if "summary" in entry:
        m = re.search(r'<img[^>]+src="([^"]+)"', entry.summary)
        if m:
            return m.group(1)

    # 3. FALLBACK → OpenGraph Scraping
    link = entry.get("link")
    if link:
        try:
            html = requests.get(link, timeout=3, headers={
                "User-Agent": "Mozilla/5.0"
            }).text

            soup = BeautifulSoup(html, "html.parser")
            og = soup.find("meta", property="og:image")
            if og and og.get("content"):
                return og["content"]
        except:
            pass

    return None


# =========================================
#  FETCH 10 NEWS WITH IMAGES
# =========================================
def fetch_top_10_from_feed(name, url, limit=10):
    feed = feedparser.parse(url)
    articles = []

    for idx, entry in enumerate(feed.entries[:limit]):
        article_id = f"{name.replace(' ', '_')}-{idx}"
        image_url = extract_image(entry)

        article = {
            "id": article_id,
            "source": name or "",
            "title": entry.get("title", "") or "",
            "link": entry.get("link", "") or "",
            "published": entry.get("published", "") or "",
            "content": entry.get("summary", "") or entry.get("description", "") or "",
            "image": image_url or "",   # ALWAYS STRING
        }

        articles.append(article)

    return articles


# =========================================
#  FETCH ALL NEWS
# =========================================
def news_fetch_agent():
    all_news = []
    for name, url in NEWS_SOURCES.items():
        try:
            items = fetch_top_10_from_feed(name, url, limit=10)
            all_news.extend(items)
            print(f"Fetched {len(items)} articles from {name}")
        except Exception as e:
            print(f"Error fetching from {name}: {e}")
    return all_news


# =========================================
#  CHROMADB SETUP
# =========================================
def get_collection():
    client = chromadb.PersistentClient(path="chroma_db")
    embedding_fn = embedding_functions.DefaultEmbeddingFunction()

    return client.get_or_create_collection(
        name="news_collection",
        embedding_function=embedding_fn
    )


def clear_collection(collection):
    data = collection.get()
    ids = data.get("ids", [])

    if ids:
        collection.delete(ids=ids)
        print(f"Cleared {len(ids)} documents from 'news_collection'.")
    else:
        print("Collection already empty.")


# =========================================
#  SAVE NEWS TO CHROMADB
# =========================================
def save_to_chromadb(articles):
    collection = get_collection()
    clear_collection(collection)

    ids, documents, metadatas = [], [], []

    for article in articles:
        ids.append(article["id"])
        documents.append(f"{article['title']}\n\n{article['content']}")

        metadatas.append({
            "source": article["source"] or "",
            "title": article["title"] or "",
            "link": article["link"] or "",
            "published": article["published"] or "",
            "image": article["image"] or "",
        })

    if ids:
        collection.add(ids=ids, documents=documents, metadatas=metadatas)
        print(f"Saved {len(ids)} articles to ChromaDB.")
    else:
        print("No articles to save.")


# =========================================
#  EXAMPLE QUERY
# =========================================
def example_query():
    collection = get_collection()

    query = "latest election updates in India"
    result = collection.query(query_texts=[query], n_results=5)

    print(f"\nTop results for query: '{query}'\n")

    if not result["ids"] or not result["ids"][0]:
        print("No results found.")
        return

    for i in range(len(result["ids"][0])):
        print(f"Result {i+1}:")
        print(" Title:", result["metadatas"][0][i]["title"])
        print(" Source:", result["metadatas"][0][i]["source"])
        print(" Link:", result["metadatas"][0][i]["link"])
        print(" Published:", result["metadatas"][0][i]["published"])
        print(" Image:", result["metadatas"][0][i]["image"])
        print(" Snippet:", result["documents"][0][i][:200], "...\n")


# =========================================
#  MAIN EXECUTION
# =========================================
if __name__ == "__main__":
    collection = get_collection()
    print("Total documents BEFORE:", collection.count())

    news_list = news_fetch_agent()

    # Save ONLY to ChromaDB here
    save_to_chromadb(news_list)

    collection = get_collection()
    print("Total documents AFTER:", collection.count())

    example_query()
