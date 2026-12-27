import os
import re
from typing import Any, Dict, List, Optional

import requests


class FactCheckService:
    """
    Google Fact Check Tools API integration with rating normalization
    and semantic claim verification.

    Features:
    - Queries Google Fact Check API for existing professional fact checks.
    - Normalizes ratings across diverse fact-checking organizations
      (PolitiFact, Snopes, FactCheck.org, Reuters, AP, AFP, etc.).
    - Computes semantic similarity between the candidate claim and
      the fact-checked statement to avoid topical false positives.
    - Gracefully disables when GOOGLE_FACTCHECK_API_KEY is not configured.
    """

    # Reputable fact-checking organizations and their quality weights
    HIGH_QUALITY_PUBLISHERS = {
        "politifact": 0.95,
        "snopes": 0.95,
        "factcheck.org": 0.95,
        "reuters": 0.95,
        "reuters fact check": 0.95,
        "associated press": 0.95,
        "ap fact check": 0.95,
        "afp fact check": 0.95,
        "afp": 0.92,
        "washington post": 0.92,
        "the washington post": 0.92,
        "bbc": 0.92,
        "bbc reality check": 0.95,
        "full fact": 0.92,
        "lead stories": 0.90,
        "check your fact": 0.88,
        "usatoday": 0.88,
        "usa today": 0.88,
    }

    # Rating normalization mappings
    FALSE_RATINGS = [
        r"\bfalse\b",
        r"\bpants on fire\b",
        r"\bincorrect\b",
        r"\buntrue\b",
        r"\bfake\b",
        r"\bhoax\b",
        r"\bfour pinocchios\b",
        r"\bthree pinocchios\b",
        r"\bfabricated\b",
        r"\bmisleading\b",
        r"\bscam\b",
        r"\bdebunked\b",
        r"\bnot true\b",
        r"\bwrong\b",
        r"\binaccurate\b",
        r"\bdisproven\b",
        r"\bflawed\b",
    ]

    TRUE_RATINGS = [
        r"\btrue\b",
        r"\bcorrect\b",
        r"\baccurate\b",
        r"\bmostly true\b",
        r"\bverified\b",
        r"\bconfirmed\b",
        r"\bgenuine\b",
        r"\blegit\b",
        r"\bauthentic\b",
    ]

    MIXED_RATINGS = [
        r"\bhalf true\b",
        r"\bmixture\b",
        r"\bpartly false\b",
        r"\bpartly true\b",
        r"\bmixed\b",
        r"\bmostly false\b",
        r"\bmissing context\b",
        r"\bmisleading context\b",
        r"\bunproven\b",
        r"\bunverified\b",
        r"\btwo pinocchios\b",
        r"\bone pinocchio\b",
        r"\bneeds context\b",
        r"\bpartially correct\b",
    ]

    def __init__(self):
        print("=" * 60)
        print("Initializing Google Fact Check Service")
        print("=" * 60)

        self.api_key = os.getenv("GOOGLE_FACTCHECK_API_KEY")
        self.enabled = bool(self.api_key)

        if self.enabled:
            print("Google Fact Check Service: ENABLED")
        else:
            print(
                "Google Fact Check Service: DISABLED "
                "(GOOGLE_FACTCHECK_API_KEY not configured)"
            )

    def normalize_rating(self, textual_rating: str) -> str:
        """
        Normalize diverse publisher rating strings to TRUE, FALSE, MIXED, or UNKNOWN.
        """
        if not textual_rating:
            return "UNKNOWN"

        clean = textual_rating.strip().lower()

        # Check FALSE first (including "mostly false" or "half false" if not strictly mixed)
        for pattern in self.FALSE_RATINGS:
            if re.search(pattern, clean):
                # Verify it's not a mixed rating like "mostly false" or "half true"
                for mixed_pattern in self.MIXED_RATINGS:
                    if re.search(mixed_pattern, clean):
                        return "MIXED"
                return "FALSE"

        for pattern in self.TRUE_RATINGS:
            if re.search(pattern, clean):
                for mixed_pattern in self.MIXED_RATINGS:
                    if re.search(mixed_pattern, clean):
                        return "MIXED"
                return "TRUE"

        for pattern in self.MIXED_RATINGS:
            if re.search(pattern, clean):
                return "MIXED"

        return "UNKNOWN"

    def assess_publisher_quality(self, publisher_name: str, site: str = "") -> float:
        """
        Assess publisher quality score between 0.50 and 0.95.
        """
        target = f"{publisher_name} {site}".strip().lower()
        for known, quality in self.HIGH_QUALITY_PUBLISHERS.items():
            if known in target:
                return quality
        return 0.70

    def search(
        self,
        query: str,
        language_code: str = "en",
        page_size: int = 10,
    ) -> Dict[str, Any]:
        """
        Search Google Fact Check Tools API.
        Returns an empty result when the service is disabled.
        """
        if not self.enabled:
            return {
                "enabled": False,
                "query": query,
                "claims": [],
                "message": "Fact-check service is not configured (missing GOOGLE_FACTCHECK_API_KEY).",
            }

        url = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

        params = {
            "key": self.api_key,
            "query": query,
            "languageCode": language_code,
            "pageSize": page_size,
        }

        try:
            response = requests.get(
                url,
                params=params,
                timeout=15,
            )

            response.raise_for_status()
            data = response.json()

            return {
                "enabled": True,
                "query": query,
                "claims": data.get("claims", []),
            }

        except requests.RequestException as exc:
            return {
                "enabled": True,
                "query": query,
                "claims": [],
                "error": str(exc),
            }

    def search_and_normalize(
        self,
        claim: str,
        similarity_model=None,
        min_similarity: float = 0.55,
    ) -> List[Dict[str, Any]]:
        """
        Search Google Fact Check API and normalize findings with semantic similarity matching.
        """
        search_res = self.search(query=claim, page_size=10)
        raw_claims = search_res.get("claims", [])
        if not raw_claims:
            return []

        normalized_items: List[Dict[str, Any]] = []

        for item in raw_claims:
            claim_reviewed = item.get("text", "")
            if not claim_reviewed:
                continue

            # Calculate semantic similarity
            relevance = 0.50
            if similarity_model is not None and hasattr(similarity_model, "encode"):
                try:
                    import torch
                    from sentence_transformers import util

                    emb1 = similarity_model.encode(claim, convert_to_tensor=True)
                    emb2 = similarity_model.encode(claim_reviewed, convert_to_tensor=True)
                    cos_sim = util.cos_sim(emb1, emb2).item()
                    relevance = max(0.0, min(1.0, float(cos_sim)))
                except Exception as e:
                    relevance = self._token_overlap_similarity(claim, claim_reviewed)
            else:
                relevance = self._token_overlap_similarity(claim, claim_reviewed)

            reviews = item.get("claimReview", [])
            for review in reviews:
                pub_info = review.get("publisher", {})
                pub_name = pub_info.get("name", "Fact-Checking Publisher")
                pub_site = pub_info.get("site", "")
                textual_rating = review.get("textualRating", "")
                url = review.get("url", "")
                title = review.get("title", "")
                review_date = review.get("reviewDate", "")

                norm_rating = self.normalize_rating(textual_rating)
                pub_quality = self.assess_publisher_quality(pub_name, pub_site)
                is_relevant = (relevance >= min_similarity) and (norm_rating in {"TRUE", "FALSE", "MIXED"})

                normalized_items.append({
                    "claim": claim_reviewed,
                    "publisher": pub_name,
                    "publisher_site": pub_site,
                    "title": title or f"Fact Check: {claim_reviewed[:60]}...",
                    "url": url,
                    "review_date": review_date,
                    "rating": textual_rating,
                    "normalized_rating": norm_rating,
                    "relevance_score": round(relevance, 4),
                    "publisher_quality": round(pub_quality, 4),
                    "relevant": is_relevant,
                })

        # Sort by relevance and publisher quality descending
        normalized_items.sort(
            key=lambda x: (x.get("relevant", False), x.get("relevance_score", 0.0) * x.get("publisher_quality", 0.0)),
            reverse=True,
        )
        return normalized_items

    def _token_overlap_similarity(self, text1: str, text2: str) -> float:
        """Fallback token jaccard similarity when embedding model unavailable."""
        t1 = set(re.findall(r"\w+", text1.lower()))
        t2 = set(re.findall(r"\w+", text2.lower()))
        if not t1 or not t2:
            return 0.0
        intersection = t1.intersection(t2)
        union = t1.union(t2)
        return len(intersection) / len(union)

    def check_claim(self, claim: str) -> Dict[str, Any]:
        """Convenience method for checking a single claim."""
        return self.search(claim)

    def health(self) -> Dict[str, Any]:
        """Return service status."""
        return {
            "enabled": self.enabled,
            "configured": bool(self.api_key),
        }