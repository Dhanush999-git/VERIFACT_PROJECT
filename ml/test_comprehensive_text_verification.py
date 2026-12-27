import json
import os
import sys
import requests

from services.claim_extractor import ClaimExtractor
from services.factcheck_service import FactCheckService
from services.verdict_engine import VerdictEngine
from services.proposition_checker import PropositionChecker
from models.text_nli_detector import TextNLIVerifier


def run_tests():
    print("=" * 70)
    print("VERIFACT TEXT VERIFICATION COMPREHENSIVE TEST SUITE")
    print("=" * 70)

    results = []

    def report(name, passed, detail=""):
        status = "PASSED" if passed else "FAILED"
        print(f"[{status}] {name}")
        if detail:
            print(f"       Detail: {detail}")
        results.append((name, passed, detail))

    # -------------------------------------------------------------
    # 1. CLAIM EXTRACTION
    # -------------------------------------------------------------
    ce = ClaimExtractor()

    # 1.1 Single factual claim
    single_res = ce.extract("The Earth revolves around the Sun.")
    report(
        "Claim Extraction: Single claim",
        single_res["has_claims"] and len(single_res["claims"]) == 1 and single_res["claims"][0]["claim"] == "The Earth revolves around the Sun",
        f"Extracted {len(single_res['claims'])} claim(s)"
    )

    # 1.2 Multiple claims in one paragraph
    multi_text = "India won the T20 World Cup in 2024. The Eiffel Tower was built in 1889."
    multi_res = ce.extract(multi_text)
    report(
        "Claim Extraction: Multiple independent claims in one paragraph",
        multi_res["has_claims"] and len(multi_res["claims"]) == 2,
        f"Extracted {len(multi_res['claims'])} claims"
    )

    # 1.3 Dates, numbers, and entities detection
    dates_numbers_res = ce.extract("NASA spent $4.5 billion on the Artemis program in 2023.")
    c0 = dates_numbers_res["claims"][0] if dates_numbers_res["claims"] else {}
    report(
        "Claim Extraction: Dates and numerical values handling",
        c0.get("has_dates") and c0.get("has_numbers") and c0.get("has_entities"),
        f"Dates: {c0.get('has_dates')}, Numbers: {c0.get('has_numbers')}, Entities: {c0.get('has_entities')}"
    )

    # 1.4 Opinions and questions filter
    opinion_res = ce.extract("Hello world! Do you like pizza? In my opinion chocolate is the best flavor.")
    report(
        "Claim Extraction: Distinguish claims from opinions, greetings, questions",
        not opinion_res["has_claims"] and len(opinion_res["skipped_sentences"]) >= 2,
        f"Skipped sentences: {len(opinion_res['skipped_sentences'])}, Reason: {opinion_res['reason']}"
    )

    # 1.5 Empty and invalid input handling
    try:
        ce.extract("")
        report("Claim Extraction: Reject empty input", False, "Failed to raise ValueError")
    except ValueError:
        report("Claim Extraction: Reject empty input", True, "Successfully raised ValueError")

    try:
        ce.extract("a" * 10001)
        report("Claim Extraction: Reject excessively long input (>10,000 chars)", False, "Failed to raise ValueError")
    except ValueError:
        report("Claim Extraction: Reject excessively long input (>10,000 chars)", True, "Successfully raised ValueError")

    # -------------------------------------------------------------
    # 2. FACT-CHECK SERVICE & RATING NORMALIZATION
    # -------------------------------------------------------------
    fc = FactCheckService()
    report(
        "Fact-Check: Normalization of FALSE ratings",
        fc.normalize_rating("Pants on Fire!") == "FALSE" and fc.normalize_rating("Incorrect") == "FALSE",
        "Pants on Fire -> FALSE, Incorrect -> FALSE"
    )
    report(
        "Fact-Check: Normalization of TRUE ratings",
        fc.normalize_rating("True") == "TRUE" and fc.normalize_rating("Accurate") == "TRUE",
        "True -> TRUE, Accurate -> TRUE"
    )
    report(
        "Fact-Check: Normalization of MIXED ratings",
        fc.normalize_rating("Mostly False") == "MIXED" and fc.normalize_rating("Half True") == "MIXED",
        "Mostly False -> MIXED, Half True -> MIXED"
    )
    report(
        "Fact-Check: Publisher quality weighting",
        fc.assess_publisher_quality("PolitiFact") >= 0.90 and fc.assess_publisher_quality("Unknown Blog") <= 0.75,
        f"PolitiFact: {fc.assess_publisher_quality('PolitiFact')}, Unknown Blog: {fc.assess_publisher_quality('Unknown Blog')}"
    )

    # -------------------------------------------------------------
    # 3. NLI MODEL & LABEL MAPPING
    # -------------------------------------------------------------
    nli = TextNLIVerifier()
    pred_support = nli.predict(
        claim="The Eiffel Tower is in Paris.",
        evidence="The Eiffel Tower is a famous wrought-iron lattice tower located in Paris, France."
    )
    report(
        "NLI: Entailment mapping to SUPPORTS",
        pred_support["verdict"] == "SUPPORTS" and pred_support["confidence"] > 0.8,
        f"Verdict: {pred_support['verdict']}, Confidence: {pred_support['confidence']}"
    )

    pred_refute = nli.predict(
        claim="The Eiffel Tower is in Rome.",
        evidence="The Eiffel Tower is a landmark located in Paris, France, not in Italy."
    )
    report(
        "NLI: Contradiction mapping to REFUTES",
        pred_refute["verdict"] == "REFUTES" and pred_refute["confidence"] > 0.8,
        f"Verdict: {pred_refute['verdict']}, Confidence: {pred_refute['confidence']}"
    )

    pred_neutral = nli.predict(
        claim="The Eiffel Tower had a light show yesterday.",
        evidence="The Eiffel Tower was constructed from 1887 to 1889 as the centerpiece of the 1889 World's Fair."
    )
    report(
        "NLI: Inconclusive mapping to NOT_ENOUGH_INFO",
        pred_neutral["verdict"] == "NOT_ENOUGH_INFO",
        f"Verdict: {pred_neutral['verdict']}, Confidence: {pred_neutral['confidence']}"
    )

    # -------------------------------------------------------------
    # 4. PROPOSITION CHECKER DIRECTIONAL REVERSAL
    # -------------------------------------------------------------
    prop_checker = PropositionChecker()
    prop_res = prop_checker.check(
        claim="The Earth revolves around the Sun",
        evidence="The Sun revolves around the Earth"
    )
    report(
        "Proposition Checker: Subject-Object Directional Reversal",
        prop_res.get("relationship") == "REVERSED",
        f"Detected relationship: {prop_res.get('relationship')}"
    )

    # -------------------------------------------------------------
    # 5. VERDICT ENGINE DECISION LOGIC
    # -------------------------------------------------------------
    ve = VerdictEngine()

    # Supported decision
    dec_sup = ve.decide(
        claim="The Earth revolves around the Sun",
        factcheck_results=[],
        nli_result={"scores": {"supports": 0.85, "refutes": 0.05, "neutral": 0.10}, "source_results": [{"verdict": "SUPPORTS", "strength": 0.9, "source_quality": 0.85}], "evidence_count": 3}
    )
    report(
        "Verdict Engine: REAL decision from supporting evidence",
        dec_sup["verdict"] == "REAL" and dec_sup["confidence"] > 0.6,
        f"Verdict: {dec_sup['verdict']}, Confidence: {dec_sup['confidence']}"
    )

    # Refuted decision
    dec_ref = ve.decide(
        claim="The moon is made of cheese",
        factcheck_results=[],
        nli_result={"scores": {"supports": 0.0, "refutes": 0.90, "neutral": 0.10}, "source_results": [{"verdict": "REFUTES", "strength": 0.95, "source_quality": 0.90}], "evidence_count": 2}
    )
    report(
        "Verdict Engine: FAKE decision from refuting evidence",
        dec_ref["verdict"] == "FAKE" and dec_ref["confidence"] > 0.6,
        f"Verdict: {dec_ref['verdict']}, Confidence: {dec_ref['confidence']}"
    )

    # Conflicting sources -> UNVERIFIED
    dec_conf = ve.decide(
        claim="Controversial disputed event occurred",
        factcheck_results=[],
        nli_result={"scores": {"supports": 0.50, "refutes": 0.50, "neutral": 0.0}, "source_results": [{"verdict": "SUPPORTS", "strength": 0.5}, {"verdict": "REFUTES", "strength": 0.5}], "evidence_count": 2}
    )
    report(
        "Verdict Engine: Preserve contradictory sources as UNVERIFIED",
        dec_conf["verdict"] == "UNVERIFIED" and "conflicting" in dec_conf["reason"].lower(),
        f"Verdict: {dec_conf['verdict']}, Reason: {dec_conf['reason']}"
    )

    # -------------------------------------------------------------
    # 6. FASTAPI ENDPOINT (http://127.0.0.1:8000/verify/text)
    # -------------------------------------------------------------
    try:
        api_res = requests.post(
            "http://127.0.0.1:8000/verify/text",
            json={"text": "India won the T20 World Cup in 2024."},
            timeout=30
        )
        api_data = api_res.json()
        report(
            "ML API: POST /verify/text responds with multi-claim contract",
            api_res.status_code == 200 and "result" in api_data and "claims" in api_data["result"],
            f"Status: {api_res.status_code}, Verdict: {api_data.get('result', {}).get('verdict')}, Claims: {len(api_data.get('result', {}).get('claims', []))}"
        )
    except Exception as e:
        report("ML API: POST /verify/text", False, f"Exception: {e}")

    # -------------------------------------------------------------
    # 7. EXPRESS BACKEND PROXY (http://localhost:5000/api/verify/text)
    # -------------------------------------------------------------
    try:
        backend_res = requests.post(
            "http://localhost:5000/api/verify/text",
            json={"text": "India won the T20 World Cup in 2024."},
            timeout=30
        )
        backend_data = backend_res.json()
        report(
            "Backend: POST /api/verify/text proxies correctly to ML service",
            backend_res.status_code == 200 and backend_data.get("success") is True,
            f"Status: {backend_res.status_code}, Success: {backend_data.get('success')}"
        )
    except Exception as e:
        report("Backend: POST /api/verify/text", False, f"Exception: {e}")

    # -------------------------------------------------------------
    # 8. MONGODB SCAN PERSISTENCE (http://localhost:5000/api/scans)
    # -------------------------------------------------------------
    try:
        test_scan_payload = {
            "scan_type": "text",
            "input_label": "Automated Test Verification",
            "verdict": "REAL",
            "confidence": 85.5,
            "user_id": "guest-user",
            "details": {
                "claims": [{"id": 1, "claim": "Test claim", "verdict": "REAL", "confidence": 0.855}],
                "classifier": {"model": "GhostFaith/distilbert-fakenews", "label": "LABEL_0"}
            }
        }
        scan_save_res = requests.post(
            "http://localhost:5000/api/scans",
            json=test_scan_payload,
            timeout=10
        )
        saved_scan = scan_save_res.json()
        saved_id = saved_scan.get("id") or saved_scan.get("_id")
        report(
            "MongoDB: POST /api/scans persists scan record",
            scan_save_res.status_code == 200 and bool(saved_id),
            f"Saved Scan ID: {saved_id}"
        )
    except Exception as e:
        report("MongoDB: POST /api/scans", False, f"Exception: {e}")

    # -------------------------------------------------------------
    # SUMMARY
    # -------------------------------------------------------------
    print("\n" + "=" * 70)
    print("TEST SUITE SUMMARY")
    print("=" * 70)
    passed_count = sum(1 for _, p, _ in results if p)
    failed_count = sum(1 for _, p, _ in results if not p)
    print(f"Total Tests : {len(results)}")
    print(f"Passed      : {passed_count}")
    print(f"Failed      : {failed_count}")
    print("=" * 70)

    if failed_count > 0:
        sys.exit(1)
    else:
        sys.exit(0)


if __name__ == "__main__":
    run_tests()
