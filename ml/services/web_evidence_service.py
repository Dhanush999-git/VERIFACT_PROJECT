from services.google_news_service import GoogleNewsService
from services.publisher_url_finder import PublisherURLFinder
from services.article_extractor import ArticleExtractor
from services.google_news_decoder import decode_google_news_url


class WebEvidenceService:
    def __init__(self):
        print("=" * 60)
        print("Initializing Web Evidence Service")
        print("=" * 60)

        self.google_news = GoogleNewsService()
        self.publisher_finder = PublisherURLFinder()
        self.article_extractor = ArticleExtractor()

        print("Web Evidence Service ready.")
        print("=" * 60)

    def search(
        self,
        claim: str,
        max_results: int = 5
    ):
        if not claim or not claim.strip():
            raise ValueError("Claim cannot be empty.")

        news_results = self.google_news.search(
            query=claim,
            max_results=max_results
        )

        evidence_sources = []

        for article in news_results:
            title = article.get("title")
            publisher = article.get("source")
            google_news_url = article.get("google_news_url")
            publisher_url = article.get("publisher_url")
            description = article.get("description")

            if not title or not publisher:
                continue

            article_url = None
            resolved = False

            # 1. Primary: Decode Google News tracking URL to direct publisher URL
            if google_news_url:
                try:
                    decoded = decode_google_news_url(google_news_url)
                    if decoded:
                        article_url = decoded
                        resolved = True
                except Exception as e:
                    print(f"Google News URL decode error: {e}")

            # 2. Secondary fallback: Search publisher site if direct decode didn't resolve
            if not article_url and publisher_url:
                try:
                    finder_match = self.publisher_finder.find(
                        title=title,
                        publisher=publisher,
                        publisher_url=publisher_url
                    )
                    if finder_match:
                        article_url = finder_match.get("url")
                        resolved = True
                except Exception as error:
                    print(f"Publisher resolution failed: {error}")

            # 3. Extract full article text if URL resolved
            article_text = None
            if article_url:
                try:
                    article_text = self.article_extractor.extract(article_url)
                except Exception as error:
                    print(f"Article extraction failed for {article_url}: {error}")

            # 4. Determine evidence text (Do not treat raw search titles as evidence passages)
            evidence_text = None
            evidence_type = None

            if article_text and len(article_text.strip()) >= 80:
                evidence_text = article_text
                evidence_type = "article"
            elif description and len(description.strip()) >= 80 and description.strip().lower() != title.strip().lower():
                # Legitimate detailed RSS description
                evidence_text = description.strip()
                evidence_type = "rss_description"
            else:
                # Raw title only - do NOT count as evaluated evidence passage
                evidence_text = None
                evidence_type = "unextracted_source"

            evidence_sources.append({
                "title": title,
                "publisher": publisher,
                "google_news_url": google_news_url,
                "publisher_url": publisher_url,
                "article_url": article_url or google_news_url,
                "published": article.get("published"),
                "description": description,
                "article_text": article_text,
                "evidence_text": evidence_text,
                "evidence_type": evidence_type,
                "resolved": resolved,
                "extracted": bool(article_text),
            })

        return evidence_sources