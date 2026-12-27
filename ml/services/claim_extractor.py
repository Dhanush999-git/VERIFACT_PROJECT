import re
from typing import Any, Dict, List, Tuple


class ClaimExtractor:
    """
    Extracts individual, verifiable factual claims from submitted text.
    
    Requirements:
    - Identify individual verifiable factual claims.
    - Separate multiple claims in one paragraph or compound sentence.
    - Preserve original claim text.
    - Handle dates, numbers, names, locations, and organizations.
    - Distinguish factual claims from opinions, questions, greetings,
      and unsupported interpretations.
    - Validate empty, excessively long, and invalid inputs.
    - If no verifiable factual claim is found, explain why clearly.
    """

    # Subjective opinion indicators
    OPINION_MARKERS = [
        r"\bin my opinion\b",
        r"\bi think\b",
        r"\bi believe\b",
        r"\bi feel\b",
        r"\bfrom my perspective\b",
        r"\bpersonally\b",
        r"\bi love\b",
        r"\bi hate\b",
        r"\bi like\b",
        r"\bi prefer\b",
        r"\bthe best\b",
        r"\bthe worst\b",
        r"\bwonderful\b",
        r"\bterrible\b",
        r"\bhorrible\b",
        r"\bawesome\b",
        r"\bdelicious\b",
        r"\bdisgusting\b",
        r"\bit seems to me\b",
        r"\bto be honest\b",
        r"\bfrankly speaking\b",
    ]

    # Conversational greetings / meta markers
    GREETING_MARKERS = [
        r"^hello\b",
        r"^hi\b",
        r"^hey\b",
        r"^good morning\b",
        r"^good afternoon\b",
        r"^good evening\b",
        r"^welcome\b",
        r"^greetings\b",
        r"^thanks for reading\b",
        r"^thank you\b",
        r"^subscribe\b",
        r"^please like and share\b",
        r"^bye\b",
        r"^goodbye\b",
    ]

    # Question starters
    QUESTION_STARTERS = [
        r"^is\b",
        r"^are\b",
        r"^was\b",
        r"^were\b",
        r"^do\b",
        r"^does\b",
        r"^did\b",
        r"^can\b",
        r"^could\b",
        r"^would\b",
        r"^should\b",
        r"^what\b",
        r"^when\b",
        r"^where\b",
        r"^who\b",
        r"^whom\b",
        r"^whose\b",
        r"^which\b",
        r"^why\b",
        r"^how\b",
    ]

    # Factual signal regex patterns
    DATE_PATTERN = re.compile(
        r"\b(?:18|19|20)\d{2}\b|"
        r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+\d{1,2}(?:st|nd|rd|th)?,?\s*(?:\d{4})?\b|"
        r"\b\d{1,2}/\d{1,2}/\d{2,4}\b|"
        r"\b\d{4}-\d{2}-\d{2}\b",
        re.IGNORECASE,
    )

    NUMBER_STAT_PATTERN = re.compile(
        r"\b\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:percent|%|million|billion|trillion|thousand|hundred|km|miles|kg|lbs|tons|meters|ft|usd|eur|inr|gbp|\$|€|£|₹))?\b|"
        r"\b(?:first|second|third|fourth|fifth|billion|million|trillion|hundred|thousand)\b",
        re.IGNORECASE,
    )

    # Named entity / title capitalization pattern (words capitalized not at sentence start)
    NAMED_ENTITY_PATTERN = re.compile(
        r"(?<=[a-z]\s)[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*|"
        r"\b(?:NASA|WHO|UN|UNESCO|FBI|CIA|NATO|EU|ISRO|CDC|FDA|BBC|CNN|BJP|INC|USA|UK|US|PM|President|Minister|CEO|Dr\.|Prof\.)\b"
    )

    # Verbs indicating factual assertions or actions
    FACTUAL_VERB_PATTERN = re.compile(
        r"\b(?:is|are|was|were|has|have|had|been|became|becomes|orbit|orbits|orbited|revolve|revolves|revolved|"
        r"announced|discovered|invented|signed|passed|won|lost|defeated|elected|appointed|died|killed|"
        r"born|built|founded|created|launched|released|reported|confirmed|denied|approved|banned|"
        r"increased|decreased|reached|dropped|fell|rose|manufactured|stated|claims?|declared|"
        r"conducted|published|showed|proved|revealed|contains?|causes?|caused|leads?|led|produces?|"
        r"destroyed|attacked|invaded|located|operates?|funded|established|constructed|discovered)\b|"
        r"\b\w+(?:ed|es|s)\b",
        re.IGNORECASE,
    )

    def __init__(self):
        print("ClaimExtractor initialized.")

    def _split_into_sentences(self, text: str) -> List[str]:
        """
        Split text into sentences while protecting abbreviations and numbers.
        """
        cleaned = text.strip()
        if not cleaned:
            return []

        # Replace common abbreviations periods with placeholder
        protected = cleaned
        abbrevs = [
            ("U.S.", "U_S_"),
            ("U.K.", "U_K_"),
            ("Dr.", "Dr_"),
            ("Mr.", "Mr_"),
            ("Mrs.", "Mrs_"),
            ("Ms.", "Ms_"),
            ("Prof.", "Prof_"),
            ("Jan.", "Jan_"),
            ("Feb.", "Feb_"),
            ("Aug.", "Aug_"),
            ("Sept.", "Sept_"),
            ("Oct.", "Oct_"),
            ("Nov.", "Nov_"),
            ("Dec.", "Dec_"),
            ("i.e.", "i_e_"),
            ("e.g.", "e_g_"),
            ("vs.", "vs_"),
            ("al.", "al_"),
        ]
        for abbr, placeholder in abbrevs:
            protected = re.sub(re.escape(abbr), placeholder, protected, flags=re.IGNORECASE)

        # Protect decimal numbers (e.g., 3.14 -> 3_DOT_14)
        protected = re.sub(r"(\d+)\.(\d+)", r"\1_DOT_\2", protected)

        # Split on sentence boundaries, newlines, semicolons, and list markers
        # Split on . ! ? \n ; or bullet points
        raw_chunks = re.split(r"(?<=[.!?])\s+|\n+|;\s+|(?<=\n)[•\-\*]\s*|\s*[•\-\*]\s+", protected)

        sentences = []
        for chunk in raw_chunks:
            # Restore placeholders
            restored = chunk
            for abbr, placeholder in abbrevs:
                restored = restored.replace(placeholder, abbr)
            restored = restored.replace("_DOT_", ".")
            restored = restored.strip()
            if restored:
                sentences.append(restored)

        return sentences

    def _is_question(self, sentence: str) -> bool:
        """Check if sentence is an interrogative query."""
        s = sentence.strip().lower()
        if s.endswith("?"):
            return True
        for pattern in self.QUESTION_STARTERS:
            if re.search(pattern, s):
                # If it starts with question word and has no strong factual anchor, treat as question
                return True
        return False

    def _is_greeting_or_meta(self, sentence: str) -> bool:
        """Check if sentence is a conversational greeting, sign-off, or meta remark."""
        s = sentence.strip().lower()
        for pattern in self.GREETING_MARKERS:
            if re.search(pattern, s):
                return True
        # Imperatives like "Click here", "Watch this"
        if re.search(r"^(?:click here|watch this|read more|check out|share this|follow us)\b", s):
            return True
        return False

    def _is_pure_opinion(self, sentence: str) -> bool:
        """
        Check if sentence is primarily a personal opinion or subjective evaluation
        without verifiable factual substance.
        """
        s = sentence.strip().lower()
        opinion_matches = sum(1 for p in self.OPINION_MARKERS if re.search(p, s))
        
        # Check if sentence has strong factual anchors (e.g., dates, named entities, hard stats)
        has_dates = bool(self.DATE_PATTERN.search(sentence))
        has_stats = bool(self.NUMBER_STAT_PATTERN.search(sentence))
        has_entities = bool(self.NAMED_ENTITY_PATTERN.search(sentence))

        # If it has subjective markers and no hard factual anchors, classify as opinion
        if opinion_matches >= 1 and not (has_dates or has_stats or has_entities):
            return True
        if opinion_matches >= 2 and not (has_dates or has_stats):
            return True
        return False

    def _has_factual_substance(self, sentence: str) -> bool:
        """
        Evaluate whether the sentence expresses a verifiable factual assertion.
        Verifiable claims usually have:
        - A verb or state assertion (is, did, announced, won, built, etc.)
        - Named entities, locations, organizations, dates, or measurements
        - Minimum word count (at least 3 words)
        """
        words = sentence.split()
        if len(words) < 3:
            return False

        has_verb = bool(self.FACTUAL_VERB_PATTERN.search(sentence))
        has_dates = bool(self.DATE_PATTERN.search(sentence))
        has_stats = bool(self.NUMBER_STAT_PATTERN.search(sentence))
        has_entities = bool(self.NAMED_ENTITY_PATTERN.search(sentence))

        # If it has a factual verb plus at least one anchor (entity, number, date, or length >= 4 words)
        if has_verb and (has_dates or has_stats or has_entities or len(words) >= 4):
            return True

        # Assertions with entities and numbers even if verb is elided
        if (has_dates or has_stats) and (has_entities or len(words) >= 5):
            return True

        return False

    def _split_compound_claims(self, sentence: str) -> List[str]:
        """
        Split compound sentences with multiple distinct factual assertions if possible.
        E.g.: "India won the match, but Australia scored more runs."
        Only splits if both sub-clauses are complete factual assertions.
        """
        # Split on coordinating conjunctions with commas
        parts = re.split(r",\s+(?:and|while|whereas|but)\s+", sentence, flags=re.IGNORECASE)
        if len(parts) > 1:
            valid_parts = []
            for part in parts:
                p = part.strip()
                if self._has_factual_substance(p) and not self._is_question(p):
                    valid_parts.append(p)
            if len(valid_parts) == len(parts):
                return valid_parts
        return [sentence]

    def extract(self, text: str) -> Dict[str, Any]:
        """
        Extract factual claims from text.
        
        Returns:
            Dict containing:
            - text: original text
            - has_claims: bool
            - total_claims: int
            - claims: list of claim dicts
            - skipped_sentences: list of non-verifiable sentences and reasons
            - reason: explanatory string if no claims found
        """
        if not text or not isinstance(text, str):
            raise ValueError("Text cannot be empty.")

        cleaned = text.strip()
        if not cleaned:
            raise ValueError("Text cannot be empty.")

        if len(cleaned) > 10000:
            raise ValueError("Text is too long. Maximum length is 10000 characters.")

        sentences = self._split_into_sentences(cleaned)
        
        extracted_claims: List[Dict[str, Any]] = []
        skipped_sentences: List[Dict[str, str]] = []
        claim_counter = 1

        for sentence in sentences:
            s_clean = sentence.strip()
            if not s_clean:
                continue

            # Check for question
            if self._is_question(s_clean):
                skipped_sentences.append({
                    "text": s_clean,
                    "reason": "Question or interrogative sentence (not a factual assertion)"
                })
                continue

            # Check for greeting or meta directive
            if self._is_greeting_or_meta(s_clean):
                skipped_sentences.append({
                    "text": s_clean,
                    "reason": "Conversational greeting or directive"
                })
                continue

            # Check for pure opinion
            if self._is_pure_opinion(s_clean):
                skipped_sentences.append({
                    "text": s_clean,
                    "reason": "Subjective opinion or personal preference"
                })
                continue

            # Check factual substance
            if not self._has_factual_substance(s_clean):
                skipped_sentences.append({
                    "text": s_clean,
                    "reason": "Lacks sufficient verifiable factual assertions"
                })
                continue

            # Check for compound sentence split
            sub_claims = self._split_compound_claims(s_clean)
            for sub in sub_claims:
                sub_trimmed = sub.strip()
                # Clean trailing periods for query uniformity, but keep original sentence
                display_claim = sub_trimmed.rstrip(".")
                
                extracted_claims.append({
                    "id": claim_counter,
                    "claim": display_claim,
                    "original_sentence": s_clean,
                    "has_numbers": bool(self.NUMBER_STAT_PATTERN.search(sub_trimmed)),
                    "has_dates": bool(self.DATE_PATTERN.search(sub_trimmed)),
                    "has_entities": bool(self.NAMED_ENTITY_PATTERN.search(sub_trimmed)),
                })
                claim_counter += 1

        has_claims = len(extracted_claims) > 0
        reason = ""
        if not has_claims:
            if all(item["reason"].startswith("Question") for item in skipped_sentences):
                reason = "The submitted text contains only questions, not factual statements to verify."
            elif all("opinion" in item["reason"].lower() for item in skipped_sentences):
                reason = "The submitted text contains subjective personal opinions rather than verifiable factual claims."
            elif all("greeting" in item["reason"].lower() for item in skipped_sentences):
                reason = "The submitted text contains only conversational greetings or instructions."
            else:
                reason = "No verifiable factual claims were found in the submitted text."

        return {
            "text": cleaned,
            "has_claims": has_claims,
            "total_claims": len(extracted_claims),
            "claims": extracted_claims,
            "skipped_sentences": skipped_sentences,
            "reason": reason,
        }
