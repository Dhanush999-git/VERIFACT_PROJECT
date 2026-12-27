from typing import Any, Dict, List, Optional
import time

from services.claim_extractor import ClaimExtractor
from services.factcheck_service import FactCheckService
from services.web_evidence_service import WebEvidenceService
from services.evidence_nli_pipeline import EvidenceNLIPipeline
from services.verdict_engine import VerdictEngine


class MultiClaimVerifier:
    """
    Evidence-based multi-claim verification engine.

    Pipeline:
    1. Extract individual factual claims from submitted text.
    2. For each claim:
       a. Search existing professional fact checks (Google Fact Check Tools API).
       b. Retrieve relevant web/news evidence (Google News RSS -> publisher URL -> full article).
       c. Select & rank relevant evidence passages.
       d. Compare evidence with claim via ModernBERT NLI + Proposition direction checking.
       e. Decide claim-level verdict (REAL, FAKE, UNVERIFIED).
    3. Aggregate claim verdicts into an overall submission verdict (REAL, FAKE, MIXED, UNVERIFIED).
    4. Attach secondary ML linguistic prediction (DistilBERT fake-news model) as a separate signal.
    """

    def __init__(
        self,
        factcheck_service: Optional[FactCheckService] = None,
        web_evidence_service: Optional[WebEvidenceService] = None,
        evidence_nli_pipeline: Optional[EvidenceNLIPipeline] = None,
        verdict_engine: Optional[VerdictEngine] = None,
        text_detector: Optional[Any] = None,
    ):
        print("=" * 60)
        print("Initializing VeriFact Multi-Claim Verifier")
        print("=" * 60)

        self.claim_extractor = ClaimExtractor()
        self.factcheck_service = factcheck_service or FactCheckService()
        self.web_evidence_service = web_evidence_service or WebEvidenceService()
        self.evidence_nli_pipeline = evidence_nli_pipeline or EvidenceNLIPipeline()
        self.verdict_engine = verdict_engine or VerdictEngine()
        self.text_detector = text_detector

        print("VeriFact Multi-Claim Verifier initialized successfully.")
        print("=" * 60)

    def verify_single_claim(self, claim_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Verify a single extracted claim against fact-checks and web evidence.
        """
        claim_text = claim_data.get("claim", "").strip()
        claim_id = claim_data.get("id", 1)
        original_sentence = claim_data.get("original_sentence", claim_text)

        print(f"\n[Claim {claim_id}] Verifying: \"{claim_text}\"")

        # Step A: Google Fact Check
        similarity_model = getattr(self.evidence_nli_pipeline.selector, "model", None)
        factcheck_items = []
        try:
            factcheck_items = self.factcheck_service.search_and_normalize(
                claim=claim_text,
                similarity_model=similarity_model,
                min_similarity=0.55,
            )
        except Exception as e:
            print(f"Fact-check search error for claim {claim_id}: {e}")

        # Step B: Web Evidence
        web_results = []
        try:
            web_results = self.web_evidence_service.search(
                claim=claim_text,
                max_results=4,
            )
        except Exception as e:
            print(f"Web evidence search error for claim {claim_id}: {e}")

        # Step C: Collect evidence candidates
        evidence_candidates = []
        for source in web_results:
            ev_text = source.get("evidence_text")
            if not ev_text:
                continue

            evidence_candidates.append({
                "evidence_text": ev_text,
                "publisher": source.get("publisher"),
                "title": source.get("title"),
                "article_url": source.get("article_url"),
                "google_news_url": source.get("google_news_url"),
                "publisher_url": source.get("publisher_url"),
                "published": source.get("published"),
                "evidence_type": source.get("evidence_type"),
                "resolved": source.get("resolved", False),
                "extracted": source.get("extracted", False),
            })

        # Step D: Evidence + NLI verification
        evidence_verification = {
            "final_verdict": "NOT_ENOUGH_INFO",
            "confidence": 0.0,
            "scores": {"supports": 0.0, "refutes": 0.0, "neutral": 1.0},
            "source_summary": {
                "total_sources": 0,
                "supporting_sources": 0,
                "refuting_sources": 0,
                "neutral_sources": 0,
                "conflicting_sources": 0,
            },
            "source_results": [],
            "evidence_count": 0,
            "evidence_results": [],
        }

        if evidence_candidates:
            try:
                evidence_verification = self.evidence_nli_pipeline.verify_sources(
                    claim=claim_text,
                    sources=evidence_candidates,
                    selection_top_k=3,
                    ranking_top_k=4,
                )
            except Exception as e:
                print(f"NLI verification error for claim {claim_id}: {e}")

        # Step E: Decide claim verdict
        final_result = self.verdict_engine.decide(
            claim=claim_text,
            factcheck_results=factcheck_items,
            nli_result=evidence_verification,
        )

        claim_verdict = final_result.get("verdict", "UNVERIFIED")
        claim_confidence = final_result.get("confidence", 0.0)
        claim_reason = final_result.get("reason", "Available evidence is insufficient.")
        factcheck_used = final_result.get("factcheck_used", False)

        # Categorize evidence passages
        supporting_evidence = []
        refuting_evidence = []
        neutral_evidence = []

        raw_ev_results = evidence_verification.get("evidence_results", [])
        for ev in raw_ev_results:
            ev_item = {
                "evidence": ev.get("evidence"),
                "verdict": ev.get("final_evidence_verdict", "NOT_ENOUGH_INFO"),
                "confidence": ev.get("nli_confidence", 0.0),
                "source": ev.get("source", "Unknown"),
                "title": ev.get("title", ""),
                "url": ev.get("article_url") or ev.get("url") or ev.get("google_news_url", ""),
                "published": ev.get("published", ""),
                "evidence_score": ev.get("evidence_score", 0.0),
                "similarity": ev.get("similarity", 0.0),
                "proposition_relationship": ev.get("proposition_relationship"),
                "correction_reason": ev.get("correction_reason"),
            }
            if ev_item["verdict"] == "SUPPORTS":
                supporting_evidence.append(ev_item)
            elif ev_item["verdict"] == "REFUTES":
                refuting_evidence.append(ev_item)
            else:
                neutral_evidence.append(ev_item)

        return {
            "id": claim_id,
            "claim": claim_text,
            "original_sentence": original_sentence,
            "verdict": claim_verdict,
            "confidence": round(float(claim_confidence), 4),
            "reason": claim_reason,
            "factcheck_used": factcheck_used,
            "fact_checks": factcheck_items,
            "evidence_verification": evidence_verification,
            "web_evidence": web_results,
            "supporting_evidence": supporting_evidence,
            "refuting_evidence": refuting_evidence,
            "neutral_evidence": neutral_evidence,
            "has_numbers": claim_data.get("has_numbers", False),
            "has_dates": claim_data.get("has_dates", False),
            "has_entities": claim_data.get("has_entities", False),
        }

    def aggregate_verdicts(
        self,
        claims_results: List[Dict[str, Any]],
        skipped_sentences: List[Dict[str, str]],
        full_text: str,
    ) -> Dict[str, Any]:
        """
        Aggregate individual claim verdicts into a transparent overall verdict.
        Rules:
        - REAL: predominantly supported claims, 0 refuted claims.
        - FAKE: one or more key refuted claims or predominantly refuted claims.
        - MIXED: combination of supported and refuted claims.
        - UNVERIFIED: no claims found, or claims have insufficient evidence.
        """
        total = len(claims_results)

        if total == 0:
            reason = "No verifiable factual claims were found in the submitted text."
            if skipped_sentences:
                reasons = [s.get("reason", "") for s in skipped_sentences]
                if all("question" in r.lower() for r in reasons):
                    reason = "The submission contains questions rather than verifiable factual claims."
                elif all("opinion" in r.lower() for r in reasons):
                    reason = "The submission contains subjective opinions rather than verifiable facts."
            return {
                "overall_verdict": "UNVERIFIED",
                "overall_confidence": 0.0,
                "overall_reason": reason,
                "supported_count": 0,
                "refuted_count": 0,
                "unverified_count": 0,
                "total_claims": 0,
            }

        supported = [c for c in claims_results if c["verdict"] == "REAL"]
        refuted = [c for c in claims_results if c["verdict"] == "FAKE"]
        unverified = [c for c in claims_results if c["verdict"] == "UNVERIFIED"]

        n_sup = len(supported)
        n_ref = len(refuted)
        n_unv = len(unverified)

        if n_ref > 0 and n_sup == 0:
            avg_conf = sum(c["confidence"] for c in refuted) / n_ref
            overall_verdict = "FAKE"
            overall_confidence = round(avg_conf, 4)
            overall_reason = (
                f"Evidence contradicts the submitted factual claim(s) ({n_ref} of {total} claims refuted)."
            )

        elif n_sup > 0 and n_ref == 0:
            if n_unv == 0:
                avg_conf = sum(c["confidence"] for c in supported) / n_sup
                overall_verdict = "REAL"
                overall_confidence = round(avg_conf, 4)
                overall_reason = (
                    f"All verifiable claims are supported by credible evidence ({n_sup} of {total} claims verified)."
                )
            else:
                # Some supported, some unverified
                avg_conf = (sum(c["confidence"] for c in supported) / total)
                if n_sup >= n_unv:
                    overall_verdict = "REAL"
                    overall_confidence = round(avg_conf, 4)
                    overall_reason = (
                        f"{n_sup} of {total} claims are verified by credible evidence; "
                        f"{n_unv} claim(s) have insufficient independent coverage."
                    )
                else:
                    overall_verdict = "UNVERIFIED"
                    overall_confidence = round(avg_conf * 0.5, 4)
                    overall_reason = (
                        f"Only {n_sup} of {total} claims could be verified; "
                        f"the majority ({n_unv}) lack sufficient independent evidence."
                    )

        elif n_sup > 0 and n_ref > 0:
            if n_ref >= n_sup:
                overall_verdict = "FAKE"
                overall_confidence = round(sum(c["confidence"] for c in refuted) / n_ref, 4)
                overall_reason = (
                    f"Significant claims are contradicted by evidence ({n_ref} refuted vs {n_sup} supported)."
                )
            else:
                overall_verdict = "MIXED"
                avg_conf = (sum(c["confidence"] for c in supported + refuted)) / (n_sup + n_ref)
                overall_confidence = round(avg_conf, 4)
                overall_reason = (
                    f"The text contains a mixture of verified facts ({n_sup}) and contradicted claims ({n_ref})."
                )

        else:
            # All unverified
            overall_verdict = "UNVERIFIED"
            overall_confidence = 0.0
            overall_reason = (
                f"Available evidence is insufficient to verify the claims ({total} claim(s) unverified)."
            )

        return {
            "overall_verdict": overall_verdict,
            "overall_confidence": overall_confidence,
            "overall_reason": overall_reason,
            "supported_count": n_sup,
            "refuted_count": n_ref,
            "unverified_count": n_unv,
            "total_claims": total,
        }

    def classify_text(self, text: str) -> Dict[str, Any]:
        """
        STAGE 1: DistilBERT linguistic fake news classification only.
        """
        if not text or not isinstance(text, str):
            raise ValueError("Text cannot be empty.")

        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Text cannot be empty.")

        if self.text_detector is None:
            raise RuntimeError("Text classification model is not available.")

        pred = self.text_detector.predict(cleaned)
        verdict = pred.get("verdict") or pred.get("label", "REAL")
        confidence = float(pred.get("confidence", 0.0))
        real_prob = float(pred.get("real_probability", 0.0))
        fake_prob = float(pred.get("fake_probability", 0.0))
        model_name = pred.get("model_name") or pred.get("model", "GhostFaith/distilbert-fakenews")
        explanation = pred.get("explanation") or (
            f"The DistilBERT language model classified this text as {verdict} "
            f"({round(confidence * 100, 1)}% confidence) based on stylistic and linguistic patterns."
        )

        return {
            "verdict": verdict,
            "label": verdict,
            "confidence": confidence,
            "real_probability": real_prob,
            "fake_probability": fake_prob,
            "model_name": model_name,
            "model": model_name,
            "explanation": explanation,
            "probabilities": pred.get("probabilities", {}),
            "device": pred.get("device", "cpu"),
            "raw": pred,
        }

    def verify_factcheck(self, text: str) -> Dict[str, Any]:
        """
        STAGE 2 - STAGE 6: Evidence-based fact-checking pipeline.
        Extracts claims, searches Google News, resolves articles,
        extracts paragraphs, evaluates with ModernBERT NLI, and aggregates verdicts.
        """
        start_time = time.perf_counter()

        if not text or not isinstance(text, str):
            raise ValueError("Text cannot be empty.")

        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Text cannot be empty.")

        if len(cleaned) > 10000:
            raise ValueError("Text is too long. Maximum length is 10000 characters.")

        print("\n" + "=" * 60)
        print("VERIFACT EVIDENCE FACT-CHECKING PIPELINE")
        print("=" * 60)

        # 1. Extract claims
        extraction = self.claim_extractor.extract(cleaned)
        extracted_claims = extraction.get("claims", [])
        skipped_sentences = extraction.get("skipped_sentences", [])

        print(f"Extracted claims: {len(extracted_claims)}")
        for c in extracted_claims:
            print(f"  - [{c['id']}] {c['claim']}")

        # 2. Verify each claim independently
        claim_results: List[Dict[str, Any]] = []
        all_fact_checks: List[Dict[str, Any]] = []
        all_web_evidence: List[Dict[str, Any]] = []

        for claim_data in extracted_claims:
            c_res = self.verify_single_claim(claim_data)
            claim_results.append(c_res)
            all_fact_checks.extend(c_res.get("fact_checks", []))
            all_web_evidence.extend(c_res.get("web_evidence", []))

        # Deduplicate fact checks and web evidence
        unique_fact_checks = []
        seen_fc_urls = set()
        for fc in all_fact_checks:
            url = fc.get("url", "")
            if url and url not in seen_fc_urls:
                seen_fc_urls.add(url)
                unique_fact_checks.append(fc)
            elif not url:
                unique_fact_checks.append(fc)

        unique_web_evidence = []
        seen_web_urls = set()
        for we in all_web_evidence:
            url = we.get("article_url") or we.get("google_news_url", "")
            if url and url not in seen_web_urls:
                seen_web_urls.add(url)
                unique_web_evidence.append(we)
            elif not url:
                unique_web_evidence.append(we)

        # 3. Aggregate verdicts
        aggregation = self.aggregate_verdicts(
            claims_results=claim_results,
            skipped_sentences=skipped_sentences,
            full_text=cleaned,
        )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000)

        # Calculate actual evaluated passages (processed by NLI)
        evaluated_passages_count = sum(
            len(c.get("evidence_verification", {}).get("evidence_results", []))
            for c in claim_results
        )

        # Collect supporting, refuting, and unverified claims
        all_supporting_evidence = []
        all_refuting_evidence = []
        unverified_claims = []

        for c in claim_results:
            all_supporting_evidence.extend(c.get("supporting_evidence", []))
            all_refuting_evidence.extend(c.get("refuting_evidence", []))
            if c.get("verdict") == "UNVERIFIED":
                unverified_claims.append(c)

        primary_evidence_verification = (
            claim_results[0].get("evidence_verification")
            if claim_results
            else {
                "final_verdict": aggregation["overall_verdict"],
                "confidence": aggregation["overall_confidence"],
                "scores": {"supports": 0.0, "refutes": 0.0, "neutral": 1.0},
                "source_summary": {
                    "total_sources": len(unique_web_evidence),
                    "supporting_sources": aggregation["supported_count"],
                    "refuting_sources": aggregation["refuted_count"],
                    "neutral_sources": aggregation["unverified_count"],
                    "conflicting_sources": 1 if aggregation["overall_verdict"] == "MIXED" else 0,
                },
                "source_results": [],
                "evidence_count": evaluated_passages_count,
                "evidence_results": [],
            }
        )

        fact_check_result = {
            "overall_verdict": aggregation["overall_verdict"],
            "verdict": aggregation["overall_verdict"],
            "overall_confidence": aggregation["overall_confidence"],
            "confidence": aggregation["overall_confidence"],
            "explanation": aggregation["overall_reason"],
            "reason": aggregation["overall_reason"],
            "extracted_claims": claim_results,
            "retrieved_sources": len(unique_web_evidence),
            "evaluated_passages": evaluated_passages_count,
            "supporting_evidence": all_supporting_evidence,
            "refuting_evidence": all_refuting_evidence,
            "unverified_claims": unverified_claims,
            "has_claims": extraction.get("has_claims", False),
            "total_claims": aggregation["total_claims"],
            "supported_count": aggregation["supported_count"],
            "refuted_count": aggregation["refuted_count"],
            "unverified_count": aggregation["unverified_count"],
            "claims": claim_results,
            "skipped_sentences": skipped_sentences,
            "factcheck_used": any(c.get("factcheck_used", False) for c in claim_results),
            "fact_checks": unique_fact_checks,
            "web_evidence": unique_web_evidence,
            "evidence_verification": primary_evidence_verification,
            "executionTimeMs": elapsed_ms,
        }

        print("\n" + "=" * 60)
        print("VERIFACT EVIDENCE FACT-CHECK COMPLETE")
        print(f"Verdict: {fact_check_result['overall_verdict']}")
        print(f"Sources retrieved: {len(unique_web_evidence)}, Evaluated passages: {evaluated_passages_count}")
        print("=" * 60)

        return fact_check_result

    def verify(self, text: str) -> Dict[str, Any]:
        """
        Execute full end-to-end verification of submitted text.
        Executes DistilBERT first, then evidence fact-checking,
        returning structured separate model_result and fact_check_result.
        """
        start_time = time.perf_counter()

        if not text or not isinstance(text, str):
            raise ValueError("Text cannot be empty.")

        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Text cannot be empty.")

        if len(cleaned) > 10000:
            raise ValueError("Text is too long. Maximum length is 10000 characters.")

        # 1. DistilBERT classification (Stage 1)
        model_result = None
        if self.text_detector is not None:
            try:
                model_result = self.classify_text(cleaned)
            except Exception as e:
                print(f"DistilBERT classification error: {e}")

        # 2. Fact-checking pipeline (Stages 2-6)
        fact_check_result = self.verify_factcheck(cleaned)

        elapsed_ms = round((time.perf_counter() - start_time) * 1000)

        result_payload = {
            "text": cleaned,
            "verdict": fact_check_result["overall_verdict"],
            "confidence": fact_check_result["overall_confidence"],
            "reason": fact_check_result["explanation"],
            "has_claims": fact_check_result["has_claims"],
            "total_claims": fact_check_result["total_claims"],
            "supported_count": fact_check_result["supported_count"],
            "refuted_count": fact_check_result["refuted_count"],
            "unverified_count": fact_check_result["unverified_count"],
            "claims": fact_check_result["claims"],
            "skipped_sentences": fact_check_result["skipped_sentences"],
            "factcheck_used": fact_check_result["factcheck_used"],
            "fact_checks": fact_check_result["fact_checks"],
            "web_evidence": fact_check_result["web_evidence"],
            "evidence_verification": fact_check_result["evidence_verification"],
            "classifier": model_result,
            "model_result": model_result,
            "fact_check_result": fact_check_result,
            "executionTimeMs": elapsed_ms,
        }

        return result_payload
