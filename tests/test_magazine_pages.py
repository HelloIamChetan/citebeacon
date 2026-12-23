import unittest

from insurance_rag.pdf_reader import magazine_answers as answers
from insurance_rag.pdf_reader.magazine_pages import PageSearch, with_pages, focused_keys


class PageTests(unittest.TestCase):
    def test_adjacent_explanation_requires_shared_phrases_and_no_gap(self):
        shared = "Annual orchard frost losses by pear variety and region "
        docs = {i: "Unrelated material" for i in range(30)}
        docs.update({1: shared + "cold storage exclusions", 2: shared + "harvest limits " + "12 " * 81})
        question = "Why did cold storage exclusions affect harvest limits?"
        self.assertEqual(PageSearch(docs).select(question), [1, 2])
        docs[3] = docs.pop(2)
        self.assertEqual(len(PageSearch(docs).select(question)), 1)

    def test_question_stem_does_not_win_over_subject(self):
        search = PageSearch({1: "How many and what would apples",
                             2: "Orchard yield apples", 3: "Pears"})
        self.assertEqual(search.select("How many apples and what would orchard yield?"), [2])

    def test_output_scale_after_starting_amount(self):
        for suffix, expected in [("lakh", "lakh"), ("cr", "crore"), ("lakh crore", "lakh crore")]:
            label = f"₹5K monthly after 8 years (₹ {suffix})"
            self.assertEqual(answers.formatted_cell("14.0", "", label, ""), "₹14.0 " + expected)

    def test_missing_chunk_and_close_comparison(self):
        search = PageSearch({3: "Harvest table autumn pears", 7: "Harvest table spring pears",
                             9: "Pear growers annual interview"})
        self.assertEqual(search.select("Compare harvest table pears"), [3, 7])
        self.assertEqual(search.select("Harvest table pears"), [3])
        self.assertEqual(search.select("rainfall"), [])

    def test_printed_stars_and_scorecard(self):
        search = PageSearch({1: "Farm scorecard apple 5★ harvest " + "10 " * 85,
                             2: "Farm scorecard apple five-star harvest"})
        self.assertGreater(search.rank("Five-star apple harvest scorecard")[0][1],
                           search.rank("Five-star apple harvest scorecard")[1][1])
        self.assertEqual(search.select("Five-star apple harvest scorecard"), [1])

    def test_image_evidence_has_own_page_and_numbers(self):
        items, labels = with_pages({"4": dict(page=2, text="Other")}, [9], {9: 1}, {9: {"25"}})
        self.assertEqual(list(items), ["page9", "4"])
        self.assertEqual(items["page9"]["image"], 1)
        claim = dict(text="Pears rose by 25%", evidence=["page9"])
        result = answers.resolve_claims([claim], items, {}, labels)
        self.assertEqual(result["citations"], ["page9"])
        with self.assertRaises(ValueError):
            answers.resolve_claims([dict(claim, text="Pears rose by 26%")], items, {}, labels)

    def test_percent_words_stay_bound_to_measurement(self):
        normalize = answers.normalize_percent_words
        self.assertEqual(normalize("Six per cent fell", "6% fell").strip(), "fell")
        for source in ("minus six per cent", "twenty-six per cent", "six years", "six point six percent"):
            self.assertEqual(normalize(source, "6%"), "6%")
        for claim in ("-6%", "6 years", "₹6", "16%", "0.6%"):
            self.assertEqual(normalize("six percent", claim), claim)
        self.assertIn("6 years", normalize("six percent", "6% over 6 years"))

    def test_masked_page_with_written_rate(self):
        items, labels = with_pages({}, [8], {8: 1}, {8: set()}, {"8": "Six per cent improved."})
        claim = dict(text="6% improved", evidence=["page8"])
        self.assertEqual(answers.resolve_claims([claim], items, {}, labels)["answer"], "6% improved")
        with self.assertRaises(ValueError):
            answers.resolve_claims([dict(claim, text="8% improved")], items, {}, labels)

    def test_focus_keeps_the_explanation_and_fallback(self):
        items = {"1": dict(page=2, role="passage", text="Reason"),
                 "2": dict(page=5, role="passage", text="Other")}
        self.assertEqual(focused_keys("Why?", items, [2]), ["1"])
        self.assertEqual(focused_keys("Why?", items, []), ["1", "2"])
        self.assertEqual(focused_keys("What?", items, [2]), [])

    def test_equivalent_image_decimals_and_direction(self):
        items, labels = with_pages({}, [9], {9: 1}, {9: {"2.50", "-3.4"}})
        def check(text):
            return answers.resolve_claims([dict(text=text, evidence=["page9"])], items, {}, labels)
        for text in ("Revenue was ₹2.5 lakh", "Yield fell 3.4%", "Yield declined by 3.40 per cent"):
            self.assertEqual(check(text)["answer"], text)
        for text in ("Yield rose 3.4%", "Yield fell to 3.4%", "Yield fell 3.4% then rose 3.4%",
                     "Revenue was ₹2.51 lakh", "Loss was -2.5%", "Profit was 3.4"):
            with self.assertRaises(ValueError):
                check(text)

    def test_duration_with_starting_balance(self):
        title = "Can savings last 40 years? How long ₹5 lakh lasts"
        self.assertEqual(answers.formatted_cell("12", "3 per cent", "Debt", title), "12 years")
        self.assertEqual(answers.formatted_cell("12", "Rate", "Balance (₹ crore)", title), "₹12 crore")
        self.assertEqual(answers.formatted_cell("12", "Rate", "Yield (%)", title), "12%")
        self.assertEqual(answers.render_cells("{1.2.3} years", {"{1.2.3}": "12 years"}), "12 years")
