"""Fictional single-issue search results, independent of the model."""
import unittest

from insurance_rag.pdf_reader.magazine_router import members, route


def article(name):
    return dict(id=name, fields={"title": {"value": "Inside " + name}, "subtitle": {"value": None}})


class MagazineRouterTests(unittest.TestCase):
    def setUp(self):
        self.a, self.b = article("Orchid Labs"), article("Cedar Health")
        self.records = {
            n: dict(article=self.a if n <= 12 or n == 31 else self.b if n > 20 else None,
                    inferred_article=self.a if n == 13 else None)
            for n in reversed(range(1, 32))
        }
        self.ranked = [(n, n, None) for n in range(1, 21)]

    def test_expand_in_source_order_only_with_full_support(self):
        for query in ("Orchid Labs", "Summarise Orchid Labs", "Tell me about Orchid Labs"):
            result = route(query, self.records, self.ranked, None)
            self.assertEqual(result.articles, (self.a["id"],))
            self.assertIn("12/20", result.reason)
            self.assertEqual(members(self.records, result.articles[0]), [*range(1, 13), 31])
        self.assertEqual(route("Orchid", self.records, self.ranked[:12], None).mode, "chunks")
        self.records[12]["article"] = None
        self.assertEqual(route("Orchid Labs", self.records, self.ranked, None).mode, "chunks")

    def test_specific_uncertain_and_manual(self):
        for query in ("Orchid Labs FY26 revenue", "Why Orchid Labs?", "Cedar Health",
                      "Orchid Lab", "how to prune roses", "inflation and interest rates"):
            self.assertEqual(route(query, self.records, self.ranked, None).mode, "chunks")
        self.assertEqual(route("Orchid Labs", self.records, self.ranked, None, True).mode, "chunks")

    def test_subject_windows_and_ambiguous_fallback(self):
        def separate(parts):
            self.assertEqual(parts, ["cedar health", "orchid labs"])
            return [[(21, 1, 1)], self.ranked]

        for query in ("Compare Cedar Health and Orchid Labs", "Cedar Health vs. Orchid Labs"):
            result = route(query, self.records, self.ranked, separate)
            self.assertEqual(result.articles, (self.b["id"], self.a["id"]))
        self.records[14]["article"] = article("Orchid Labs update")
        self.assertEqual(route(query, self.records, self.ranked, separate).mode, "chunks")

    def test_reading_context_keeps_ownership_separate(self):
        from insurance_rag.pdf_reader.magazine_router import reading_context

        page = dict(page=2, classification=dict(label="editorial", action="keep_editorial", regions=[]),
                    blocks=[dict(type="paragraph", article=None, inferred_article=self.a["id"])])
        records = {n: dict(article=None, inferred_article=None, grid={"ref": "table"}, pdf_page=2)
                   for n in (27, 26, 25, 24)}
        records[24].update(inferred_article=self.a, grid=None)
        records[25].update(inferred_article=self.b, grid=None)
        self.assertEqual(reading_context(records, [page], self.a["id"]), ([24], [26, 27]))
        self.assertEqual(reading_context(records, [page], self.b["id"]), ([25], []))
        self.assertEqual(members(records, self.a["id"]), [])
        for other in (None, self.b["id"]):
            mixed = dict(page, blocks=page["blocks"] + [dict(type="heading", article=other)])
            self.assertEqual(reading_context(records, [mixed], self.a["id"]), ([24], []))
        page["blocks"] = [dict(type="paragraph", article=self.a["id"])]
        self.assertEqual(reading_context(records, [page], self.a["id"]), ([24], [26, 27]))
        page["classification"]["regions"] = [{"box": [0, 0, 10, 10]}]
        self.assertEqual(reading_context(records, [page], self.a["id"]), ([24], []))
