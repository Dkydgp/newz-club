from flask import Flask, render_template, request
from news_trending import get_top_trending_news_embeddings
import sqlite3
from datetime import datetime, timedelta
import pytz

IST = pytz.timezone("Asia/Kolkata")
DB_PATH = "news_archive.db"

app = Flask(__name__)


# ============================
# HOME PAGE
# ============================
@app.route("/")
def home():
    news = get_top_trending_news_embeddings(top_k=10)

    last_updated = datetime.now(IST).strftime("%d %b %Y, %I:%M %p")

    return render_template("index.html", news_list=news, last_updated=last_updated)


# ============================
# ARCHIVE PAGE
# ============================
@app.route("/archive")
def archive():
    start = request.args.get("start")
    end   = request.args.get("end")

    news = get_last_15_days_news(start, end)

    return render_template(
        "archive.html",
        news_list=news,
        start_date=start,
        end_date=end
    )


# ============================
# FETCH NEWS FROM ARCHIVE TABLE
# ============================
def get_last_15_days_news(start_date=None, end_date=None):
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    if start_date and end_date:
        # user-selected range (raw fetched_at comparison)
        cur.execute(
            """
            SELECT source, title, link, published, image, fetched_at
            FROM news_archive
            WHERE fetched_at BETWEEN ? AND ?
            ORDER BY fetched_at DESC;
            """,
            (start_date, end_date)
        )
    else:
        # default: last 15 days from now (in UTC stored string)
        fifteen_days_ago = datetime.utcnow() - timedelta(days=15)
        cutoff = fifteen_days_ago.isoformat(timespec="seconds")

        cur.execute(
            """
            SELECT source, title, link, published, image, fetched_at
            FROM news_archive
            WHERE fetched_at >= ?
            ORDER BY fetched_at DESC;
            """,
            (cutoff,)
        )

    rows = cur.fetchall()
    conn.close()

    news = []
    for src, title, link, published, image, fetched_at in rows:
        # Convert stored UTC string -> IST nice display
        fetched_at_ist = fetched_at  # fallback if parse fails
        try:
            dt_utc = datetime.fromisoformat(fetched_at)
            # Treat as UTC if naive
            if dt_utc.tzinfo is None:
                dt_utc = pytz.utc.localize(dt_utc)
            # Convert to IST
            dt_ist = dt_utc.astimezone(IST)
            fetched_at_ist = dt_ist.strftime("%d %b %Y, %I:%M %p")
        except Exception as e:
            print("Time parse error in archive:", e)

        news.append({
            "source": src,
            "title": title,
            "link": link,
            "published": published,
            "image": image,
            "fetched_at": fetched_at,          # raw stored value
            "fetched_at_ist": fetched_at_ist,  # pretty IST string
        })

    return news


# ============================
# MAIN
# ============================
if __name__ == "__main__":
    app.run(debug=True)
