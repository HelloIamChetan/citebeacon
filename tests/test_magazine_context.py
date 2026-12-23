"""Local discovery around fictional magazine hits."""
import unittest

import numpy as np

from insurance_rag.pdf_reader import chart_images as charts
from insurance_rag.pdf_reader.magazine_index import continuation, grid_context


def record(n, text, kind="prose", ref=None):
    return dict(ordinal=n, type=kind, text=text, article={"id": "fruit"}, section=None,
                page_digest="a", pdf_page=1, next_chunk_id=None, inferred_article=None,
                grid=dict(ref=ref, title="Pear yield") if ref else None)


class ContextTests(unittest.TestCase):
    def test_heading_and_siblings_stay_on_their_source(self):
        records = {1: record(1, "Pear yield"), 2: record(2, "May", "table", "a"),
                   3: record(3, "June", "table", "a"),
                   4: dict(record(4, "July", "table", "a"), page_digest="other")}
        self.assertEqual(list(grid_context(records, {}, "fruit", {1})), [2, 3])
        del records[2]["grid"]["title"]
        self.assertEqual(list(grid_context(records, {}, "May harvest", {1})), [2, 3])
        self.assertEqual(list(grid_context(records, {}, "fruit", {2})), [3])

    def test_fragment_crosses_caption_only_with_matching_scope(self):
        records = {1: record(1, "The harvest begins"), 2: record(2, "Illustration", "caption"),
                   3: record(3, "in May.")}
        self.assertEqual(continuation(records, records[1]), 3)
        for change in (dict(section={"id": "s"}), dict(article=None), dict(pdf_page=2),
                       dict(page_digest="b"), dict(text="New topic")):
            self.assertIsNone(continuation({**records, 3: dict(records[3], **change)}, records[1]))
        records[2]["type"] = "heading"
        self.assertIsNone(continuation(records, records[1]))

    def test_wide_panel_requires_unique_heading_and_aligned_years(self):
        rgb = np.full((400, 600, 3), 255, np.uint8)
        grid = dict(title="Yield", columns=[dict(text="Year")],
                    rows=[[dict(text="FY22")], [dict(text="FY23")]])
        anchors = [("Yield", charts.Box(50, 40, 155, 60)),
                   ("FY22", charts.Box(90, 225, 125, 240)),
                   ("FY23", charts.Box(390, 225, 425, 240))]
        rules = [charts.Box(50, 265, 550, 266)]
        panel, = charts.wide_panel(grid, anchors, rules, rgb)
        self.assertLess(panel.top, 40)
        self.assertTrue(240 < panel.bottom < 265)
        for bad in (anchors[:-1], anchors + anchors[:1]):
            with self.assertRaises(charts.Gap):
                charts.wide_panel(grid, bad, rules, rgb)

    def test_segment_panel_excludes_subtitle_and_checks_legend(self):
        rgb = np.full((400, 600, 3), 255, np.uint8)
        grid = dict(title="Harvest", columns=[dict(text="Fruit")],
                    rows=[[dict(text=k), dict(text=v)] for k, v in
                          (("Apple", "22"), ("Pear", "28"), ("Plum", "50"))])
        anchors = [("Harvest", charts.Box(50, 40, 155, 60)),
                   ("Apple • Pear • Plum", charts.Box(55, 125, 330, 140)),
                   ("22", charts.Box(65, 220, 95, 240)),
                   ("28", charts.Box(200, 220, 230, 240)),
                   ("50", charts.Box(400, 220, 430, 240))]
        rules = [charts.Box(50, 280, 550, 281)]
        panel, = charts.wide_panel(grid, anchors, rules, rgb)
        self.assertTrue(110 < panel.top < 125)
        anchors[1] = ("Apple • Pear", anchors[1][1])
        with self.assertRaises(charts.Gap):
            charts.wide_panel(grid, anchors, rules, rgb)

    def test_prose_stem_and_independent_company_row(self):
        from insurance_rag.pdf_reader.magazine_index import prose_matches, row_matches
        records = {1: record(1, "Orchard story"), 2: record(2, "Founder of the orchard"),
                   3: record(3, "Fruit", "table", "a")}
        records[3].update(pdf_page=8, page_digest="b")
        records[3]["grid"]["rows"] = [[{"text": "Golden Pear / Farm"}]]
        self.assertEqual(prose_matches(records, "Who founded it?", {1}), [2])
        self.assertEqual(row_matches(records, "Revenue of Golden Pear?"), [3])
        self.assertEqual(row_matches(records, "Revenue of Golden Pears?"), [])

    def test_following_explanation_is_separate_and_bounded(self):
        from insurance_rag.pdf_reader.magazine_index import following_context
        records = {1: record(1, "A harvest"), 2: record(2, "Why", "heading"),
                   3: record(3, "The rain stopped.")}
        def follow(query="Why did yields fall?"):
            return list(following_context(records, query, [1]))
        self.assertEqual(follow(), [(1, 3)])
        self.assertEqual(follow("Which fruit?"), [])
        for change in (dict(article=None), dict(inferred_article={"id": "x"}),
                       dict(page_digest="other"), dict(section={"id": "other"})):
            records[2] = dict(record(2, "Why", "heading"), **change)
            self.assertEqual(follow(), [])

    def test_heading_stops_before_unrelated_value(self):
        from insurance_rag.pdf_reader.magazine_index import heading_callout
        records = {1: record(1, "Pear yield", "heading"),
                   2: record(2, "% change. 1; 2; 3; 4.", "caption"),
                   3: record(3, "Pears 7% — Output rose in June", "caption")}
        self.assertEqual(heading_callout(records, 1), 3)
        for change in (dict(type="heading"), dict(article=None), dict(page_digest="b"),
                       dict(inferred_article={"id": "x"}), dict(section={"id": "s"})):
            self.assertIsNone(heading_callout({**records, 2: dict(records[2], **change)}, 1))


class DetailTests(unittest.TestCase):
    def test_colon_and_pronoun_boundaries(self):
        from insurance_rag.pdf_reader.magazine_answers import link_explanations
        a, b = record(1, "The rule:"), record(2, "They pick fruit.")
        items = {"1": {}, "2": {}}
        link_explanations(items, {"1": a, "2": b}, "Why pick?")
        self.assertEqual(items["1"]["following_explanation"], "2")
        for value in (a, b):
            value["inferred_article"] = value.pop("article")
            value["article"] = None
        self.assertEqual(continuation({1: a, 2: b}, a), 2)
        for change in (dict(section={"id": "x"}), dict(inferred_article=None),
                       dict(pdf_page=2), dict(page_digest="b"), dict(type="caption")):
            self.assertIsNone(continuation({1: a, 2: dict(b, **change)}, a))
        self.assertIsNone(continuation({2: b}, dict(a, text="Rule: example.")))


class MissingContextTests(unittest.TestCase):
    def test_short_label_and_split_sentence(self):
        from insurance_rag.pdf_reader.magazine_index import missing_context
        rows = {1: record(1, "Fruit score"), 2: record(2, "It measures ripeness.")}
        self.assertEqual(list(missing_context(rows, "What is the fruit score?", {1})), [2])
        self.assertEqual(list(missing_context(rows, "What is the cost?", {1})), [])
        rows = {1: record(1, "If fruit ripens,"), 2: record(2, "Photo", "caption"),
                3: dict(record(3, "pick it."), pdf_page=2, page_digest="b",
                        article=None, inferred_article={"id": "fruit"})}
        self.assertEqual(list(missing_context(rows, "When?", {1})), [3])
        for change in (dict(pdf_page=3), dict(inferred_article=None), dict(text="Unrelated topic.")):
            self.assertEqual(list(missing_context({**rows, 3: dict(rows[3], **change)}, "When?", {1})), [])
