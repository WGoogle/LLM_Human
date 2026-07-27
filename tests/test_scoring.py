import unittest

from insurance_edit_score.critical import critical_changes
from insurance_edit_score.domain import analyze_domain_changes, coverage_polarity_reversal
from insurance_edit_score.scoring import score_edit
from insurance_edit_score.semantic import canonicalize_domain_terms, split_units


def fake_embedding(*_args):
    return {
        "score": 90.0, "source_coverage": 90.0, "reviewed_coverage": 90.0,
        "alignment_score": 90.0, "document_similarity": 90.0,
        "model": "test-model", "source_units": 1, "reviewed_units": 1,
        "alignments": [],
    }


def clear_nli(*_args):
    return {"contradiction": False, "factual_correction": False, "comparisons": []}


class ScoringTests(unittest.TestCase):
    def test_semantic_splitter_handles_sentences_and_lists(self):
        self.assertEqual(
            split_units("First claim. Second claim.\n- Third claim"),
            ["First claim.", "Second claim.", "Third claim"],
        )

    def test_unchanged_is_maximum_without_calling_judge(self):
        def fail(*_args):
            raise AssertionError("judge should not be called")

        result = score_edit("Your claim is approved.", "Your claim is approved.", judge=fail)
        self.assertEqual(result["score"], 100)
        self.assertEqual(result["band"], "accepted_as_is")

    def test_cosmetic_changes_are_ignored(self):
        result = score_edit("Hello, SAM!\n", "hello sam")
        self.assertEqual(result["score"], 100)

    def test_sentence_punctuation_is_ignored(self):
        result = score_edit("We received it. Thank you.", "We received it — thank you!")
        self.assertEqual(result["score"], 100)

    def test_amount_change_is_detected_and_capped(self):
        result = score_edit(
            "Your deductible is $500.",
            "Your deductible is $1,500.",
            semantic_scorer=fake_embedding,
            nli_scorer=clear_nli,
        )
        self.assertLessEqual(result["score"], 70)
        self.assertEqual(result["critical_changes"][0]["kind"], "money")

    def test_negation_change_cannot_hide_in_long_text(self):
        prefix = "We reviewed the documents and policy details carefully. " * 20
        contradiction = {"contradiction": True, "factual_correction": False, "comparisons": []}
        result = score_edit(
            prefix + "This loss is covered.", prefix + "This loss is not covered.",
            semantic_scorer=fake_embedding, nli_scorer=lambda *_: contradiction,
        )
        self.assertLessEqual(result["score"], 40)

    def test_llm_factual_fix_applies_cap(self):
        assessment = {
            "semantic_preservation": 95,
            "primary_purpose": "factual_correction",
            "factual_correction": True,
            "contradiction": False,
            "missing_content": False,
            "compliance_change": False,
            "severity": "high",
            "summary": "Corrected coverage.",
            "evidence": [],
        }
        result = score_edit("Coverage applies.", "Coverage does not apply.", mode="ai", judge=lambda *_: assessment)
        self.assertLessEqual(result["score"], 55)

    def test_embedding_score_supplies_semantic_preservation(self):
        embedding = {
            "score": 92.0,
            "source_coverage": 91.0,
            "reviewed_coverage": 93.0,
            "model": "test-model",
            "source_units": 1,
            "reviewed_units": 1,
            "alignments": [],
        }
        result = score_edit(
            "Please send photographs.",
            "Kindly provide pictures.",
            semantic_scorer=lambda *_: embedding,
            nli_scorer=clear_nli,
        )
        self.assertEqual(result["semantic_preservation"], 92.0)
        self.assertEqual(result["embedding"]["model"], "test-model")

    def test_local_nli_contradiction_applies_cap(self):
        nli = {"contradiction": True, "factual_correction": False, "comparisons": []}
        result = score_edit(
            "Coverage applies.", "Coverage is excluded.",
            semantic_scorer=fake_embedding, nli_scorer=lambda *_: nli,
        )
        self.assertLessEqual(result["score"], 40)

    def test_only_two_modes_are_accepted(self):
        with self.assertRaises(ValueError):
            score_edit("A", "B", mode="lexical")

    def test_critical_extractor_normalizes_currency_commas(self):
        self.assertEqual(critical_changes("Limit: $1,000", "Limit: $1000"), [])

    def test_critical_extractor_normalizes_currency_words(self):
        self.assertEqual(critical_changes("Paid 2500 USD", "Paid $2,500"), [])

    def test_non_modal_require_and_claim_noun_are_not_critical(self):
        changes = critical_changes(
            "Contact us if you need more help with the claim review.",
            "Get in touch if you require further help during the claim review.",
        )
        self.assertEqual(changes, [])

    def test_polite_request_is_not_an_obligation_change(self):
        changes = critical_changes("Send the form.", "Could you please send the form?")
        self.assertNotIn("obligation", {item.kind for item in changes})

    def test_insurance_abbreviations_are_canonicalized(self):
        self.assertEqual(
            canonicalize_domain_terms("The ACV and ALE are listed on the EOB."),
            "The actual cash value and additional living expenses are listed on the explanation of benefits.",
        )

    def test_context_confirmed_entity_correction_is_detected(self):
        domain = analyze_domain_changes(
            "Your adjuster is Robin Chen.",
            "Your adjuster is Rowan Chen.",
            "Rowan Chen is the assigned adjuster.",
            {"alignments": [], "reverse_alignments": []},
        )
        self.assertEqual(domain["context_confirmed_entities"], ["Rowan Chen"])

    def test_context_confirmed_entity_correction_caps_score(self):
        result = score_edit(
            "Your adjuster is Robin Chen.",
            "Your adjuster is Rowan Chen.",
            "Rowan Chen is the assigned adjuster.",
            semantic_scorer=fake_embedding,
            nli_scorer=clear_nli,
        )
        self.assertLessEqual(result["score"], 55)

    def test_acronyms_and_line_boundaries_are_not_entities(self):
        domain = analyze_domain_changes(
            "The actual cash value is listed at Main Street.\n\nRegards,",
            "The ACV is listed at Main Street.\n\nRegards,",
            "ACV means actual cash value.",
            {"alignments": [], "reverse_alignments": []},
        )
        self.assertFalse(domain["entity_change"])

    def test_equivalent_currency_words_are_surface_equivalent(self):
        result = score_edit("Paid 2500 USD.", "Paid $2,500.")
        self.assertEqual(result["score"], 100)

    def test_context_grounded_material_addition_is_detected(self):
        embedding = {
            "alignments": [],
            "reverse_alignments": [{
                "source": "Submit the signed proof of loss form.",
                "match": "We are reviewing your claim.",
                "similarity": 0.3,
            }],
        }
        domain = analyze_domain_changes(
            "We are reviewing your claim.",
            "We are reviewing your claim. Submit the signed proof of loss form.",
            "A signed proof of loss form is required.",
            embedding,
        )
        self.assertTrue(domain["material_content_change"])

    def test_coverage_polarity_reversal_is_detected(self):
        self.assertTrue(
            coverage_polarity_reversal(
                "The deductible applies to this claim.",
                "The deductible does not apply to this claim.",
            )
        )

    def test_grounded_compliance_concept_caps_score(self):
        result = score_edit(
            "We recorded your medical information.",
            "With your consent, we recorded your medical information.",
            "Consent is required before recording medical information.",
            semantic_scorer=fake_embedding,
            nli_scorer=clear_nli,
        )
        self.assertLessEqual(result["score"], 50)
        self.assertTrue(
            coverage_polarity_reversal(
                "The policy covers wear and tear to the roof.",
                "The policy covers storm damage but excludes wear and tear.",
            )
        )


if __name__ == "__main__":
    unittest.main()
