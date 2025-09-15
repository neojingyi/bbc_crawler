
from bs4 import BeautifulSoup
import requests
import json
import time
from datetime import datetime, timezone, timedelta
from urllib.parse import urljoin
import logging
import boto3
from botocore.exceptions import BotoCoreError, ClientError
from dateutil.parser import isoparse
import os
from dotenv import load_dotenv, find_dotenv
import sys
import traceback
import signal
import hashlib

try:
    from langdetect import detect
except ImportError:
    def detect(text):
        # fallback: always return 'en' if langdetect is not installed
        return 'en'

load_dotenv(find_dotenv()) 

BASE_URL = 'https://www.bbc.co.uk'

AWS_REGION = os.getenv("AWS_REGION", "eu-west-2")
S3_BUCKET = os.getenv("S3_BUCKET", "")
DDB_TABLE = os.getenv("DDB_TABLE", "CrawledPages")
RECRAWL_AFTER_HOURS = int(os.getenv("RECRAWL_AFTER_HOURS", "24"))

DDB_PRIMARY_KEY = os.getenv("DDB_PRIMARY_KEY", "url")
RECRAWL_AFTER_HOURS = int(os.getenv("RECRAWL_AFTER_HOURS", "24"))
OVERALL_LINK_LIMIT = 5000
S3_UPLOAD_EVERY = 500  # Changed from 500 to 10

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)sZ\tlevel=%(levelname)s\tmsg=%(message)s"
)

def now_iso():
    return datetime.now(timezone.utc).isoformat()

# Global variables for emergency save
emergency_news = []
emergency_run_id = None
emergency_save_triggered = False
emergency_last_upload_index = 0

def emergency_save_handler(signum, frame):
    """Handle Ctrl+C and other interruption signals by saving remaining data to S3"""
    global emergency_news, emergency_run_id, emergency_save_triggered, emergency_last_upload_index
    
    if emergency_save_triggered:
        print("\n🛑 Emergency save already triggered, forcing exit...")
        sys.exit(1)
    
    emergency_save_triggered = True
    
    if emergency_news and emergency_run_id:
        # Only save articles that haven't been uploaded yet
        start_index = emergency_last_upload_index
        remaining_articles = emergency_news[start_index:]
        
        if remaining_articles:
            print(f"\n🛑 Interrupt signal received! Saving {len(remaining_articles)} remaining articles to S3...")
            try:
                # Save with emergency suffix
                emergency_suffix = f".emergency-{int(time.time())}"
                upload_news_to_s3(remaining_articles, emergency_run_id, suffix=emergency_suffix)
                print(f"✅ Emergency save completed! Data saved to S3 with suffix: {emergency_suffix}")
                print(f"📊 Saved {len(remaining_articles)} remaining articles")
                logging.info(f"Emergency save completed: {len(remaining_articles)} remaining articles saved with suffix {emergency_suffix}")
            except Exception as e:
                print(f"❌ Emergency save failed: {e}")
                logging.error(f"Emergency save failed: {e}")
        else:
            print(f"\n🛑 Interrupt signal received! No remaining articles to save (all {len(emergency_news)} articles already uploaded)")
    else:
        print("\n🛑 Interrupt signal received! No data to save (emergency_news is empty)")
    
    print("🛑 Exiting...")
    sys.exit(0)

try:
    session = boto3.Session(region_name=AWS_REGION)
    s3 = session.client('s3')
    dynamodb = session.resource('dynamodb')
    table = dynamodb.Table(DDB_TABLE)

    # Auto-detect partition key name from table schema and override if needed
    try:
        ddb_client = session.client('dynamodb')
        desc = ddb_client.describe_table(TableName=DDB_TABLE)
        key_schema = desc.get("Table", {}).get("KeySchema", [])
        partition_attr = None
        sort_attr = None
        for ks in key_schema:
            if ks.get("KeyType") == "HASH":
                partition_attr = ks.get("AttributeName")
            elif ks.get("KeyType") == "RANGE":
                sort_attr = ks.get("AttributeName")
        if partition_attr and partition_attr != DDB_PRIMARY_KEY:
            logging.info(
                f"DDB key auto-detect: overriding DDB_PRIMARY_KEY from {DDB_PRIMARY_KEY} to {partition_attr}"
            )
            DDB_PRIMARY_KEY = partition_attr
        if sort_attr:
            logging.warning(
                f"DynamoDB table {DDB_TABLE} has a sort key '{sort_attr}'. "
                f"Current code only uses the partition key '{DDB_PRIMARY_KEY}'."
            )
    except Exception as e:
        logging.warning(f"Could not auto-detect DDB key schema: {e}")
except Exception as e:
    logging.error(f"Failed to initialize AWS clients: {e}")
    s3 = None
    table = None

def get_url_record(url: str):
    if not table:
        logging.error("DynamoDB table not initialized.")
        return None
    try:
        key = {DDB_PRIMARY_KEY: url}
        resp = table.get_item(Key=key)
        return resp.get("Item")
    except ClientError as e:
        logging.error(f"DDB get_item failed url={url} error={e}")
        return None
    except Exception as e:
        logging.error(f"Unexpected error in get_url_record url={url} error={e}")
        return None

def upsert_url_record(url: str, data: dict):
    if not table:
        logging.error("DynamoDB table not initialized.")
        return
    item = {DDB_PRIMARY_KEY: url}
    item.update(data)
    if "links" in item and isinstance(item["links"], list) and len(item["links"]) > 2000:
        item["links"] = item["links"][:2000]
    try:
        table.put_item(Item=item)
    except ClientError as e:
        logging.error(f"DDB put_item failed url={url} error={e}")
    except Exception as e:
        logging.error(f"Unexpected error in upsert_url_record url={url} error={e}")

def should_skip_url(url: str, recrawl_after_hours: int) -> bool:
    item = get_url_record(url)
    if not item or "last_crawled" not in item:
        return False
    try:
        last = isoparse(item["last_crawled"])
    except Exception:
        return False
    return (datetime.now(timezone.utc) - last) < timedelta(hours=recrawl_after_hours)

def fetch_url(url, delay=2.0, headers=None, timeout=10):
    t0 = time.time()
    if headers is None:
        headers = {
            'User-Agent': 'Mozilla/5.0 (compatible; MyCrawler/1.0; +https://example.com/bot)'
        }
    try:
        resp = requests.get(url, headers=headers, timeout=timeout)
        elapsed = time.time() - t0
        size = len(resp.content or b"")
        logging.info(
            f"fetch url={url} status={resp.status_code} size_bytes={size} elapsed_s={elapsed:.2f}"
        )
        time.sleep(delay)
        return resp, size
    except Exception as e:
        elapsed = time.time() - t0
        logging.error(f"fetch_failed url={url} error={e} elapsed_s={elapsed:.2f}")
        time.sleep(delay)
        return None, 0

def find_bbc_news(article_url, delay=1.0, headers=None, timeout=10):
    logging.info(f"Fetching article: {article_url}")
    try:
        article_resp, size = fetch_url(article_url, delay=delay, headers=headers, timeout=timeout)
        if article_resp is None:
            return None, None, None, [], 0, 0
        status = article_resp.status_code
        article_soup = BeautifulSoup(article_resp.text, 'html.parser')

        body = None
        selectors = [
            'main',
            '[data-component="text-block"]',
            '.article-body',
            '.article-content',
            '.story-body'
        ]
        for selector in selectors:
            body = article_soup.select_one(selector)
            if body:
                break
        if not body:
            body = article_soup

        text_elements = []
        paragraphs = body.find_all('p')
        for p in paragraphs:
            text = p.get_text(strip=True)
            if text and len(text) > 20:
                text_elements.append(text)
        divs = body.find_all('div')
        for div in divs:
            text = div.get_text(strip=True)
            if text and len(text) > 50 and not any(t in text for t in text_elements):
                text_elements.append(text)
        summary_selectors = [
            '[data-component="standfirst"]',
            '.standfirst',
            '.summary',
            '[data-testid="standfirst"]'
        ]
        for selector in summary_selectors:
            summary = article_soup.select_one(selector)
            if summary:
                summary_text = summary.get_text(strip=True)
                if summary_text and summary_text not in text_elements:
                    text_elements.insert(0, summary_text)
        description = '\n\n'.join(text_elements) if text_elements else ""

        image = None
        img_tag = article_soup.find('img')
        if img_tag and img_tag.has_attr('src'):
            image = img_tag['src']

        time_val = None
        time_tag = article_soup.find('time')
        if time_tag:
            if time_tag.has_attr('data-seconds'):
                time_val = time_tag['data-seconds']
            elif time_tag.has_attr('datetime'):
                time_val = time_tag['datetime']

        links = []
        for a in body.find_all('a', href=True):
            href = a['href']
            if href.startswith('http') or href.startswith('/'):
                links.append(href)
        full_links = []
        for link in links:
            if link.startswith('/'):
                full_links.append(BASE_URL + link)
            else:
                full_links.append(link)

        return description, image, time_val, full_links, status, size
    except Exception as e:
        logging.error(f"Error parsing article url={article_url} error={e}")
        return None, None, None, [], 0, 0

def compute_content_hash(text):
    if not text:
        return None
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def detect_language(text):
    try:
        if not text or not text.strip():
            return None
        lang = detect(text)
        return lang
    except Exception:
        return None

def upload_news_to_s3(news, run_id: str, suffix: str = ""):
    if not S3_BUCKET:
        logging.warning("S3_BUCKET not set, skipping S3 upload.")
        return
    if not s3:
        logging.error("S3 client not initialized, skipping S3 upload.")
        return
    key = f"bbc/news/{run_id.replace(':','-')}{suffix}.json"
    body = json.dumps(news, ensure_ascii=False, indent=2).encode("utf-8")
    try:
        s3.put_object(
            Bucket=S3_BUCKET,
            Key=key,
            Body=body, 
            ContentType="application/json",
            ServerSideEncryption='AES256',
        )
        logging.info(f"s3_put ok bucket={S3_BUCKET} key={key} bytes={len(body)}")
    except (BotoCoreError, ClientError) as e:
        logging.error(f"s3_put failed bucket={S3_BUCKET} key={key} error={e}", exc_info=True)
        exc_type, exc_value, exc_tb = sys.exc_info()
        tb_str = ''.join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logging.error(f"S3 upload traceback:\n{tb_str}")
    except Exception as e:
        logging.error(f"Unexpected error in upload_news_to_s3: {e}", exc_info=True)
        exc_type, exc_value, exc_tb = sys.exc_info()
        tb_str = ''.join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logging.error(f"S3 upload traceback:\n{tb_str}")

def bbc_news_crawler(categories, delay=1.0, headers=None, timeout=10, limit=5000, crawl_article_links=False, max_depth=1):
    """
    The crawler will follow links within links (i.e., recursively crawl article links found within articles)
    if crawl_article_links=True and max_depth > 0. The recursion is controlled by the max_depth parameter.
    """
    global emergency_news, emergency_run_id, emergency_last_upload_index
    
    # Set up signal handlers for emergency save
    signal.signal(signal.SIGINT, emergency_save_handler)   # Ctrl+C
    signal.signal(signal.SIGTERM, emergency_save_handler)  # Termination signal
    
    news = []
    visited = set()
    run_id = now_iso()
    
    # Update global variables for emergency save
    emergency_run_id = run_id
    emergency_last_upload_index = 0

    # Use a mutable object to track the number of articles added globally
    article_count = [0]
    s3_upload_count = [0]  # Track how many S3 uploads have been done

    # --- FIX: Only upload the *last* S3_UPLOAD_EVERY articles, not all so far ---
    # To avoid uploading the entire news list every time, we need to only upload the new batch.
    # We'll keep a pointer to the last upload index.
    last_upload_index = [0]

    def maybe_upload_to_s3(force_upload=False, reason=""):
        # Only upload to S3 if force_upload is True.
        # This disables periodic uploads every S3_UPLOAD_EVERY articles.
        if not force_upload:
            return

        if len(news) > 0:
            # For force uploads, save all articles since last upload
            start = last_upload_index[0]
            end = len(news)
            batch = news[start:end]
            suffix = f".part{end}-{reason}" if reason else f".part{end}"
            try:
                upload_news_to_s3(batch, run_id, suffix=suffix)
                upload_reason = f" ({reason})" if reason else ""
                logging.info(f"S3 upload after {end} articles (part {end}){upload_reason}")
                s3_upload_count[0] += 1
                last_upload_index[0] = end
                # Update emergency save tracking
                global emergency_last_upload_index
                emergency_last_upload_index = end
            except Exception as e:
                logging.error(f"S3 upload failed after {end} articles: {e}")

    def crawl_article(articleurl, href, category, depth):
        if articleurl in visited:
            return
        if article_count[0] >= OVERALL_LINK_LIMIT:
            # Save remaining data when limit is reached
            maybe_upload_to_s3(force_upload=True, reason="limit-reached")
            return
        visited.add(articleurl)

        skip_this_article = should_skip_url(articleurl, RECRAWL_AFTER_HOURS)
        if skip_this_article:
            logging.info(f"skip_recent url={articleurl}")
            item = get_url_record(articleurl)
            article_links = []
            if item and "links" in item and isinstance(item["links"], list):
                article_links = item["links"]
            if crawl_article_links and depth < max_depth:
                for link in article_links:
                    if article_count[0] >= OVERALL_LINK_LIMIT:
                        # Save remaining data when limit is reached
                        maybe_upload_to_s3(force_upload=True, reason="limit-reached")
                        return
                    if link.startswith(BASE_URL + '/news/articles/'):
                        link_href = link[len(BASE_URL):]
                        if link not in visited:
                            crawl_article(link, link_href, category, depth + 1)
            return

        logging.info(f"🔄 Processing article: {articleurl}")

        resp, size_first = fetch_url(articleurl, delay=delay, headers=headers, timeout=timeout)
        if resp is None:
            upsert_url_record(articleurl, {
                "last_crawled": run_id,
                "status_code": 0,
                "page_size_bytes": 0,
                "failure_count": (get_url_record(articleurl) or {}).get("failure_count", 0) + 1,
                "type": category,
            })
            return

        article_soup = BeautifulSoup(resp.text, 'html.parser')
        headline = None

        h1 = article_soup.find('h1')
        if h1:
            headline = h1.get_text(strip=True)
        if not headline:
            title_tag = article_soup.find('title')
            if title_tag:
                headline = title_tag.get_text(strip=True)
        if not headline:
            headline = "(no headline)"

        description, image, time_val, article_links, status, size = find_bbc_news(
            articleurl, delay=delay, headers=headers, timeout=timeout
        )

        if not description:
            description = f"Article from {category} category. Content extraction incomplete."
            logging.warning(f"Empty description for {articleurl}, using fallback text")
        if not headline:
            headline = f"BBC News Article - {category}"
        if not description or len(description.strip()) < 10:
            description = f"BBC News article from {category} category. Content: {headline}"

        # --- Enrich meta data: language and content hash ---
        language = detect_language(description)
        content_hash = compute_content_hash(description)

        article = {
            'id': href,
            'source': 'bbc',
            'type': category,
            'headline': headline,
            'articleurl': articleurl,
            'description': description,
            'image': image,
            'updated': time_val,
            'links': article_links,
            'run_id': run_id,
            'language': language,
            'content_hash': content_hash,
        }
        news.append(article)
        article_count[0] += 1
        
        # Update emergency save list
        global emergency_news
        emergency_news = news.copy()

        logging.info(f"article_added url={articleurl} headline={headline[:50]}... description_length={len(description)} language={language} content_hash={content_hash}")

        upsert_url_record(articleurl, {
            "last_crawled": run_id,
            "status_code": status,
            "page_size_bytes": size,
            "failure_count": 0,
            "type": category,
            "image": image,
            "headline": headline,
            "updated": time_val,
            "links": article_links,
            "source": "bbc",
            "language": language,
            "content_hash": content_hash,
        })

        # No periodic upload; only upload on force (e.g., limit reached or emergency)
        # maybe_upload_to_s3()  # <-- REMOVE this line to disable periodic upload

        if crawl_article_links and depth < max_depth:
            for link in article_links:
                if article_count[0] >= OVERALL_LINK_LIMIT:
                    # Save remaining data when limit is reached
                    maybe_upload_to_s3(force_upload=True, reason="limit-reached")
                    return
                if link.startswith(BASE_URL + '/news/articles/'):
                    link_href = link[len(BASE_URL):]
                    if link not in visited:
                        crawl_article(link, link_href, category, depth + 1)

    for category in categories:
        if article_count[0] >= OVERALL_LINK_LIMIT:
            # Save remaining data when limit is reached
            maybe_upload_to_s3(force_upload=True, reason="limit-reached")
            break
        category_url = f"{BASE_URL}/news/{category}"
        logging.info(f"Crawling category page: {category_url}")
        resp, _ = fetch_url(category_url, delay=delay, headers=headers, timeout=timeout)
        if resp is None:
            continue
        soup = BeautifulSoup(resp.text, 'html.parser')

        news_links = set()
        for a in soup.find_all('a', href=True):
            href = a['href']
            if href.startswith('/news/articles/'):
                news_links.add(href)

        news_links = list(news_links)[:limit]
        logging.info(f"category={category} found={len(news_links)} limit={limit}")

        for i, href in enumerate(news_links):
            if article_count[0] >= OVERALL_LINK_LIMIT:
                # Save remaining data when limit is reached
                maybe_upload_to_s3(force_upload=True, reason="limit-reached")
                break
            articleurl = urljoin(BASE_URL, href)
            print(f"📰 Processing article {i+1}/{len(news_links)} from {category}")
            logging.info(f"📰 Processing article {i+1}/{len(news_links)} from {category}")
            crawl_article(articleurl, href, category, depth=0)

    return news, run_id

if __name__ == "__main__":
    print("🚀 BBC News Crawler - Starting...")
    print("=" * 50)
    
    categories = [
        'world', 'uk', 'business', 'politics', 'technology', 'science',
        'health', 'newsbeat', 'disability', 'education', 'in_pictures', 'entertainment_and_arts'
    ]
    
    print(f"🎯 Target categories: {len(categories)} categories")
    print(f"📊 Categories: {', '.join(categories)}")
    print(f"📦 S3 Bucket: {S3_BUCKET}")
    print(f"🌍 AWS Region: {AWS_REGION}")
    print(f"🔍 Will fetch up to 5000 articles per category")
    print()
    
    try:
        print("🚀 Starting crawl...")
        news, run_id = bbc_news_crawler(
            categories=categories,
            delay=1.0,
            limit=5000,
            crawl_article_links=True,
            max_depth=500
        )
        
        print(f"\n✅ Crawl completed!")
        logging.info(f"crawl_done total_articles={len(news)} run_id={run_id}")
        
        if news:
            print(f"📊 Crawl Summary:")
            print(f"  - Total articles: {len(news)}")
            print(f"  - Categories found: {list(set([a['type'] for a in news]))}")
            print(f"  - Total description text: {sum(len(a.get('description', '')) for a in news)} characters")
            print(f"  - Articles with images: {len([a for a in news if a.get('image')])}")
            print(f"  - Articles with links: {len([a for a in news if a.get('links')])}")
            print(f"  - Articles with language: {len([a for a in news if a.get('language')])}")
            print(f"  - Articles with content_hash: {len([a for a in news if a.get('content_hash')])}")
            
            print(f"\n📰 Sample Articles:")
            for i, article in enumerate(news[:3]):
                print(f"  {i+1}. {article.get('headline', 'N/A')[:60]}...")
                print(f"     Type: {article.get('type', 'N/A')}")
                print(f"     Description: {len(article.get('description', ''))} chars")
                print(f"     Language: {article.get('language', 'N/A')}")
                print(f"     Content Hash: {article.get('content_hash', 'N/A')}")
        else:
            logging.warning("⚠️  No articles were crawled! This might indicate an issue.")
            print("❌ No articles were crawled!")
        
        print(f"\n📤 Starting S3 upload...")
        try:
            # Final upload of all news at the end (full file, no suffix)
            upload_news_to_s3(news, run_id)
            print(f"✅ S3 upload completed successfully!")
            print(f"🎯 File uploaded to: s3://{S3_BUCKET}/bbc/news/{run_id.replace(':','-')}.json")
            print(f"📊 Upload summary: {len(news)} articles, {sum(len(a.get('description', '')) for a in news)} total characters")
            logging.info(f"✅ S3 upload completed successfully!")
            logging.info(f"🎯 File uploaded to: s3://{S3_BUCKET}/bbc/news/{run_id.replace(':','-')}.json")
            logging.info(f"📊 Upload summary: {len(news)} articles, {sum(len(a.get('description', '')) for a in news)} total characters")
        except Exception as e:
            error_msg = f"❌ S3 upload failed: {e}"
            print(error_msg)
            logging.error(error_msg)
            logging.error("This is a critical error - S3 upload must succeed!")
            sys.exit(1)
        
        print(f"\n🎉 Crawler completed successfully!")
        print(f"🎯 Check your S3 bucket: s3://{S3_BUCKET}/bbc/news/")
        
    except Exception as e:
        error_msg = f"❌ Fatal error in main: {e}"
        print(error_msg)
        logging.error(error_msg, exc_info=True)
        exc_type, exc_value, exc_tb = sys.exc_info()
        tb_str = ''.join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logging.error(f"Main traceback:\n{tb_str}")
        sys.exit(1)
