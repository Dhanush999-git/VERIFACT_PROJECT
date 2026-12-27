import sys
import os

# Configure python path to include ml
sys.path.insert(0, os.path.abspath('ml'))

from models.text.text_detector import TextDetector
from models.text_nli_detector import TextNLIVerifier
from services.multi_claim_verifier import MultiClaimVerifier

print("=" * 70)
print("VERIFACT END-TO-END TEXT DETECTION & FACT-CHECKING SUITE")
print("=" * 70)

print("\n[INIT] Initializing Models & Verifier...")
text_detector = TextDetector()
multi_claim_verifier = MultiClaimVerifier(text_detector=text_detector)

test_scenarios = [
    {
        "category": "Legitimate News / Scientific Fact",
        "text": "The Earth revolves around the Sun in an elliptical orbit taking approximately 365.25 days.",
        "expected_factcheck": ["REAL", "UNVERIFIED"] # Real or unverified if offline
    },
    {
        "category": "Clear Fake News / Conspiracy",
        "text": "The Earth is completely flat and guarded by a 150-foot ice wall to prevent people from falling off the edge.",
        "expected_factcheck": ["FAKE"]
    },
    {
        "category": "Medical Misinformation",
        "text": "Drinking household bleach and industrial disinfectants cures COVID-19 and viral infections.",
        "expected_factcheck": ["FAKE"]
    },
    {
        "category": "Unverified / Non-Existent News",
        "text": "A secret meeting of international leaders in a submerged underwater bunker agreed to replace all paper with obsidian stone tablets yesterday.",
        "expected_factcheck": ["UNVERIFIED"]
    }
]

print("\n" + "=" * 70)
print("RUNNING SCENARIOS")
print("=" * 70)

for idx, scenario in enumerate(test_scenarios, 1):
    print(f"\n------------------------------------------------------------")
    print(f"TEST {idx}: {scenario['category']}")
    print(f"Input: \"{scenario['text']}\"")
    print(f"------------------------------------------------------------")

    # 1. Test Stage 1: DistilBERT Classification
    print("\n>>> STAGE 1: DistilBERT Classification")
    stage1 = multi_claim_verifier.classify_text(scenario['text'])
    print(f"  Model: {stage1['model_name']}")
    print(f"  Prediction: {stage1['verdict']}")
    print(f"  Confidence: {stage1['confidence'] * 100:.2f}%")
    print(f"  Real Probability: {stage1['real_probability'] * 100:.2f}%")
    print(f"  Fake Probability: {stage1['fake_probability'] * 100:.2f}%")
    print(f"  Explanation: {stage1['explanation']}")

    assert stage1['verdict'] in ['REAL', 'FAKE'], f"Invalid verdict: {stage1['verdict']}"
    assert 0.0 <= stage1['confidence'] <= 1.0, f"Invalid confidence: {stage1['confidence']}"

    # 2. Test Stage 2-6: Evidence Fact-Checking Pipeline
    print("\n>>> STAGE 2 - 6: Evidence Fact-Checking")
    stage2 = multi_claim_verifier.verify_factcheck(scenario['text'])
    print(f"  Overall Fact-Check Verdict: {stage2['overall_verdict']}")
    print(f"  Overall Confidence: {stage2['overall_confidence'] * 100:.2f}%")
    print(f"  Retrieved Sources: {stage2['retrieved_sources']}")
    print(f"  Evaluated Passages: {stage2['evaluated_passages']}")
    print(f"  Extracted Claims: {len(stage2['extracted_claims'])}")
    for c in stage2['extracted_claims']:
        print(f"    - Claim [{c['id']}]: \"{c['claim']}\" -> Verdict: {c['verdict']} (Conf: {c['confidence']})")
        print(f"      Supporting passages: {len(c.get('supporting_evidence', []))}")
        print(f"      Refuting passages: {len(c.get('refuting_evidence', []))}")

    # 3. Test Full Unified Method
    print("\n>>> UNIFIED ENDPOINT VERIFICATION")
    unified = multi_claim_verifier.verify(scenario['text'])
    assert "model_result" in unified, "Missing model_result in unified payload"
    assert "fact_check_result" in unified, "Missing fact_check_result in unified payload"
    assert unified["model_result"]["verdict"] == stage1["verdict"]
    assert unified["fact_check_result"]["overall_verdict"] == stage2["overall_verdict"]

    print("  [SUCCESS] Stage 1 & Stage 2 results are properly separated and structured!")

print("\n" + "=" * 70)
print("ALL VERIFICATION TESTS COMPLETED SUCCESSFULLY!")
print("=" * 70)

