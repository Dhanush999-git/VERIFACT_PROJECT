import json
from urllib.parse import quote, urlparse
from typing import Optional
import requests
from bs4 import BeautifulSoup

_DECODE_CACHE = {}


def decode_google_news_url(source_url: str, timeout: int = 7) -> Optional[str]:
    """
    Decodes modern obfuscated Google News RSS article URLs
    into the canonical destination publisher article URL.
    Uses Google's batchexecute RPC endpoint with page-embedded signatures.
    """
    if not source_url or not isinstance(source_url, str):
        return None

    clean_url = source_url.strip()
    if clean_url in _DECODE_CACHE:
        return _DECODE_CACHE[clean_url]

    # If it's already a non-google direct article url
    if "news.google.com" not in clean_url:
        _DECODE_CACHE[clean_url] = clean_url
        return clean_url

    try:
        path = urlparse(clean_url).path
        for prefix in ["/rss/articles/", "/articles/", "/read/"]:
            if prefix in path:
                gn_art_id = path.split(prefix)[-1]
                break
        else:
            gn_art_id = path.lstrip("/")

        page_url = f"https://news.google.com/articles/{gn_art_id}"
        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/132.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
        }

        response = requests.get(page_url, headers=headers, timeout=timeout)
        response.raise_for_status()

        soup = BeautifulSoup(response.text, "html.parser")
        div = soup.select_one("c-wiz > div")
        if not div:
            div = soup.find(
                lambda el: el.has_attr("data-n-a-sg") and el.has_attr("data-n-a-ts")
            )

        if div:
            signature = div.get("data-n-a-sg")
            timestamp = div.get("data-n-a-ts")

            if signature and timestamp:
                articles_reqs = [
                    [
                        "Fbv4je",
                        json.dumps([
                            "garturlreq",
                            [
                                [
                                    "X",
                                    "X",
                                    ["X", "X"],
                                    None,
                                    None,
                                    1,
                                    1,
                                    "US:en",
                                    None,
                                    1,
                                    None,
                                    None,
                                    None,
                                    None,
                                    None,
                                    0,
                                    1,
                                ],
                                "X",
                                "X",
                                1,
                                [1, 1, 1],
                                1,
                                1,
                                None,
                                0,
                                0,
                                None,
                                0,
                            ],
                            gn_art_id,
                            int(timestamp),
                            signature,
                        ]),
                        None,
                        "1",
                    ]
                ]

                payload = f"f.req={quote(json.dumps([articles_reqs]))}"
                batch_headers = {
                    "content-type": (
                        "application/x-www-form-urlencoded;charset=UTF-8"
                    ),
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/132.0.0.0 Safari/537.36"
                    ),
                }

                batch_url = (
                    "https://news.google.com/_/DotsSplashUi/data/batchexecute"
                    "?rpcids=Fbv4je"
                )
                batch_response = requests.post(
                    batch_url,
                    headers=batch_headers,
                    data=payload,
                    timeout=timeout,
                )
                batch_response.raise_for_status()

                for line in batch_response.text.split("\n"):
                    if "wrb.fr" in line:
                        nested_data = json.loads(line)
                        inner_json = json.loads(nested_data[0][2])
                        resolved = inner_json[1]
                        if resolved and str(resolved).startswith("http"):
                            _DECODE_CACHE[clean_url] = resolved
                            return resolved

        # Fallback: check canonical or meta refresh in response
        canonical = soup.find("link", rel="canonical")
        if (
            canonical
            and canonical.get("href")
            and "news.google.com" not in canonical.get("href")
        ):
            resolved = canonical["href"]
            _DECODE_CACHE[clean_url] = resolved
            return resolved

    except Exception:
        pass

    return None

