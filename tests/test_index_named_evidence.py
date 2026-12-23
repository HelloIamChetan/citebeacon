"""Fictional named evidence in the saved-index Ask path."""
import unittest

from insurance_rag.pdf_reader import indexed_answers as qa, chunks


def table():
    def cells(*values):
        return [dict(text=value, status="read") for value in values]
    grid = dict(columns=cells("Fund", "Category", "Annual return"),
                rows=[cells("Fern Growth", "Mid Cap", "25%"),
                      cells("Birch Equity", "Large Cap", "12%"),
                      cells("Cedar Equity", "Large Cap", "14%")], notes=[])
    return dict(text=next(chunks.row_groups(grid))[2], grid=grid, page=7, review=True)


def packet(*hits):
    return qa.packet("which mutual fund is best in large cap category",
                     [dict(id="id", name="Issue", filename="Issue.pdf", hits=hits)])[:2]


class NamedEvidence(unittest.TestCase):
    def test_row_binding(self):
        items, refs = packet(table())
        self.assertEqual(len(items), 2)
        self.assertNotIn("Fern", str(items))
        self.assertNotIn("Cedar", items["1"]["text"])
        def check(text, ids):
            return qa.validate(dict(claims=[dict(text=text, evidence=ids)]), items, refs)
        links = check("Birch Equity returned 12%.", ["1"])[0]["citations"]
        self.assertEqual([c["excerpt"] for c in links], table()["text"].splitlines()[0:3:2])
        with self.assertRaises(qa.Problem):
            check("Birch Equity returned 14%.", ["1", "2"])
        with self.assertRaises(qa.Problem):
            check("Cedar Equity returned 12%.", ["1"])

    def test_stock_column_and_unread_names(self):
        hit = table()
        hit["grid"]["columns"][0]["text"] = "Company"
        hit["text"] = hit["text"].replace("Fund |", "Company |")
        hit["grid"]["rows"][1][0]["status"] = "unread"
        items, _ = packet(hit)
        self.assertNotIn("Birch", str(items))
        self.assertIn("Cedar", str(items))

    def test_inferred_name_requires_both_passages(self):
        name = dict(text="Orchard Fund", page=3, review=False, ordinal=1, kind="prose", scope=("a","b"))
        metric = dict(name, text="AUM: 50 crore", ordinal=2)
        items, refs = packet(name, metric)
        claim = dict(text="Orchard Fund has AUM of 50 crore.", evidence=["2"])
        with self.assertRaises(qa.Problem):
            qa.validate(dict(claims=[claim]), items, refs)
        claim["evidence"].append("1")
        self.assertEqual(len(qa.validate(dict(claims=[claim]), items, refs)[0]["citations"]), 2)
        for other in [dict(metric, page=4), dict(metric, ordinal=3), dict(metric, scope=("a","c"))]:
            self.assertNotIn("name_ref", packet(name, other)[0]["2"])

    def test_exact_rating_equivalence(self):
        def validate(source, claim):
            items, refs = packet(dict(text=source, page=2, review=False))
            return qa.validate(dict(claims=[dict(text=claim, evidence=["1"])]), items, refs)
        self.assertEqual(validate("Fox earned five-star ratings.", "Fox is 5-star.")[0]["text"],
                         "Fox is 5-star.")
        self.assertTrue(validate("Fox earned 4 stars.", "Fox earned four stars."))
        for source in ["5 years", "4 stars and 5 years", "4.5 stars", "4–5 stars", "minus 5 stars",
                       "4 stars and 5 stars", "5% returns"]:
            with self.subTest(source=source), self.assertRaises(qa.Problem):
                validate(source, "Fox has five stars.")
        with self.assertRaises(qa.Problem):
            validate("Fox earned five stars.", "Fox has 5 stars and 15% returns.")
