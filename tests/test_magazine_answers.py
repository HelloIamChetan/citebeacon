import unittest
from insurance_rag.pdf_reader import magazine_answers as a


def grid(title, page, cols, rows):
    return dict(type="chart", pdf_page=page, page_digest=str(page), grid=dict(
        title=title, ref="a", columns=[dict(text=x) for x in cols],
        rows=[[dict(text=x, status="read" if x else "unread") for x in row] for row in rows]))


class AnswerTests(unittest.TestCase):
    def test_selected_measurements_render_once(self):
        cells = {"{42.2.1}": "₹38 crore", "{42.2.2}": "7.5% per year"}
        items = {"42": {"text": "North | {42.2.1}=₹38 crore | {42.2.2}=7.5% per year", "parts": ["42"]}}
        claim = {"text": "North had revenue of {42.2.1} and growth of {42.2.2} annualised.", "evidence": ["42"]}
        result = a.resolve_claims([claim], items, cells, {})
        self.assertEqual(result["answer"], "North had revenue of ₹38 crore and growth of 7.5% per year.")
        self.assertEqual(result["claims"][0]["cell_refs"], list(cells))
        self.assertEqual(a.render_cells("7% annualised", {}), "7% annualised")

    def test_legend_needs_agreement(self):
        c = grid("Fruit yield (%)", 1, ["Year", "Blue", "Orange"],
                 [["FY21", "8", "6"], ["FY22", "7", "9"], ["FY23", "4", "5"]])
        leader = grid("Who leads", 2, ["Metric", "FY21", "FY22", "FY23"],
                      [["FY", "Plum", "Pear", "Pear"]])
        self.assertEqual(a.legend(c, leader), {"Blue": "Plum", "Orange": "Pear"})
        leader["grid"]["rows"][0][3]["text"] = "Plum"
        self.assertIsNone(a.legend(c, leader))
        c["grid"]["rows"][0][1]["text"] = "6"
        self.assertIsNone(a.legend(c, leader))

    def test_cited_cells_and_complete_siblings(self):
        c = grid("Harvest", 1, ["Fruit", "Yield"], [["Plum", "6"], ["Pear", None]])
        items = {"1": dict(text="Harvest\nFruit | Yield\nPlum | 6\nPear | [unread]"),
                 "2": dict(text="Other rows"), "3": dict(text="Other page")}
        cells = a.prepare(items, {"1": c}, {a.group(c): ["1", "2"]}, {})
        def check(text, cited="1"):
            return a.resolve(dict(answer=text, citations=[cited]), items, cells, {})
        self.assertEqual(check("Plum {1.1.1}"), dict(answer="Plum 6", citations=["1", "2"]))
        for bad in ("{1.2.1}", "{1.1.2}", "{1.6}", "Plum 66", "Plum 6"):
            with self.assertRaises(ValueError):
                check(bad)
        with self.assertRaises(ValueError):
            check("{1.1.1}", "3")

    def test_prose_and_reviewed_image(self):
        items = {"1": dict(text="Orchard produced 3,120 pears"), "2": dict(text="Plot")}
        for text, cited in [("3120 pears", "1"), ("4.3%", "2")]:
            self.assertEqual(a.resolve(dict(answer=text, citations=[cited]), items, {},
                                       {"2": {"4.3"}})["answer"], text)
        with self.assertRaises(ValueError):
            a.resolve(dict(answer="4.4%", citations=["2"]), items, {}, {"2": {"4.3"}})

    def test_plain_prose_and_citation_ids_are_separate(self):
        items = {"8": dict(text="Output rose by 5% in July.")}
        answer = dict(answer="Output rose by 5% in July 2024. [8]", citations=["8"])
        self.assertEqual(a.resolve(answer, items, {}, {}, "How much in July 2024?"),
                         dict(answer="Output rose by 5% in July 2024.", citations=["8"]))
        answer["answer"] = "By 6%."
        self.assertEqual(a.resolve(answer, items, {}, {})["review_numbers"], ["6"])
        with self.assertRaises(ValueError):
            a.resolve(answer, items, {"{2.1.1}": "6%"}, {})

    def test_renderer_owns_units_and_whole_ranges(self):
        cells = {"{1.1.2}": "₹83 crore", "{1.1.3}": "50 to 70", "{1.1.4}": "22.7%"}
        self.assertEqual(a.render_cells("₹{1.1.2} crore and {1.1.4}%", cells), "₹83 crore and 22.7%")
        self.assertEqual(a.render_cells("{1.1.3} to {1.1.3}", cells), "50 to 70")
        self.assertEqual(a.formatted_cell("83", "Revenue (₹ cr)", "FY22", ""), "₹83 crore")
        self.assertEqual(a.formatted_cell("-5.0", "Growth (%)", "Cost (₹ cr)", ""), "-5.0%")
        self.assertEqual(a.formatted_cell("1.2", "Pear", "Change (% pts)", ""), "1.2 percentage points")
        with self.assertRaises(ValueError):
            a.render_cells("{1.1.2} lakh", cells)

    def test_direct_figures_bind_to_claim(self):
        c = grid("Sales (₹ cr)", 1, ["Fruit", "FY21", "FY22"],
                 [["Plum", "1,245", "-4.5"], ["Pear", "31", "17"]])
        items = {"1": dict(text="Sales\nFruit | FY21 | FY22\nPlum\nPear")}
        cells = a.prepare(items, {"1": c}, {a.group(c): ["1"]}, {})
        def check(text):
            return a.resolve(dict(answer=text, citations=["1"]), items, cells, {}, "Sales in FY21?")
        self.assertEqual(check("Plum ₹1245 crore")["verified_cells"], ["{1.1.1}"])
        self.assertEqual(check("Plum ₹−4.5 cr in FY22")["verified_cells"], ["{1.1.2}"])
        self.assertEqual(check("{1.1.1}=₹1245 cr")["answer"], "₹1,245 crore")
        for bad in ("Pear ₹1245 crore", "Plum ₹1245 crore in FY22", "Plum ₹1245 lakh",
                    "Plum ₹4.5 crore in FY22", "Plum ₹−4.50 crore in FY22",
                    "{1.1.1}=₹31 crore", "₹1245 crore", "Plum ₹1245 crore in FY23"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                check(bad)

    def test_metric_and_ambiguity(self):
        c = grid("Harvest", 1, ["Fruit", "Yield (%)", "Loss (%)"], [["Pear", "8", "6"]])
        items = {"1": dict(text="Harvest\nFruit | Yield | Loss\nPear")}
        cells = a.prepare(items, {"1": c}, {a.group(c): ["1"]}, {})
        def check(text):
            return a.resolve(dict(answer=text, citations=["1"]), items, cells, {})
        self.assertEqual(check("Pear yield 8% and loss 6%")["verified_cells"],
                         ["{1.1.1}", "{1.1.2}"])
        for bad in ("Pear yield 6%", "Pear loss 8%", "Pear loss 6 percentage points"):
            with self.assertRaises(ValueError):
                check(bad)
        cells["{1.2.1}"] = "8%"
        cells.labels["{1.2.1}"] = cells.labels["{1.1.1}"]
        with self.assertRaises(ValueError):
            check("Pear yield 8%")

    def test_short_name_requires_complete_unique_row(self):
        c = grid("Results", 1, ["Classification", "Company", "PAT growth (%)"],
                 [["Large", "Red Orchard", "8"], ["Small", "Blue Valley", None]])
        items = {"1": dict(text="Results\nCompany\nRed Orchard\nBlue Valley")}
        def check(parts):
            cells = a.prepare(items, {"1": c}, {a.group(c): parts}, {})
            return a.resolve(dict(answer="Orchard grew 8%", citations=["1"]), items,
                             cells, {}, "Which had the highest profit after tax growth?")
        self.assertEqual(check(["1"])["verified_cells"], ["{1.1.2}"])
        with self.assertRaises(ValueError):
            check(["1", "2"])
        c["grid"]["rows"][1][1]["text"] = "Blue Orchard"
        with self.assertRaises(ValueError):
            check(["1"])

    def test_dated_balance_and_fiscal_range(self):
        c = grid("Harvest", 1, ["Company", "Yield as of June 2026 (%)", "Change (% pts)"],
                 [["Pear", "8", "3"]])
        items = {"1": dict(text="Harvest\nCompany\nPear")}
        cells = a.prepare(items, {"1": c}, {a.group(c): ["1"]}, {})
        def check(month):
            text = f"Pear yield increased by 3 percentage points between March and June 2026, reaching 8% in {month}."
            return a.resolve(dict(answer=text, citations=["1"]), items, cells, {}, "Yield in June 2026?")
        self.assertEqual(check("June")["verified_cells"], ["{1.1.2}", "{1.1.1}"])
        with self.assertRaises(ValueError):
            check("March")

    def test_reviewed_panel_uses_content_and_period_axis(self):
        c = grid("Fruit", 1, ["Early", "Period", "Late"], [["2", "FY21-22", "3"]])
        panels = {a.panel_key(c): dict(page=1, ref="a", subject="Pear",
                                      rows=[["Annual gain", "% pa"]])}
        def prepare():
            items = {"1": dict(text="Fruit\nEarly | Period | Late\n2 | FY21-22 | 3")}
            cells = a.prepare(items, {"1": c}, {a.group(c): ["1"]}, {}, panels)
            return cells, items["1"]
        cells, item = prepare()
        self.assertEqual(item["inferred_subject"], "Pear")
        self.assertEqual(cells, {"{1.1.0}": "2% per year", "{1.1.2}": "3% per year"})
        self.assertEqual(a.render_cells("{1.1.0} annually", cells), "2% per year")
        c["grid"]["rows"][0][0]["text"] = "7"
        cells, item = prepare()
        self.assertNotIn("inferred_subject", item)
        self.assertEqual(cells["{1.1.0}"], "7")
        self.assertEqual(a.measured("8", "", "Cost (₹ cr)", "", "%"), "₹8 crore")
        self.assertEqual(a.formatted_cell("5", "", "Growth (% pa)", ""), "5% per year")

    def test_rendering_keeps_words_and_one_annual_unit(self):
        cells = {"{1.1.1}": "₹9 crore", "{1.1.2}": "4% per year"}
        self.assertEqual(a.render_cells("For growers {1.1.1}", cells), "For growers ₹9 crore")
        self.assertEqual(a.render_cells("Rs. {1.1.1}", cells), "₹9 crore")
        self.assertEqual(a.render_cells("{1.1.2}, per year over FY20–23", cells),
                         "4% per year over FY20–23")
        self.assertEqual(a.formatted_cell("8", "Cost (₹ cr)", "Annualised change (%)", ""),
                         "8% per year")

    def test_footnotes_are_column_specific(self):
        c = grid("Fruit", 1, ["Fruit", "Sales", "Growth (%)"], [["Pear", "-8", "4"]])
        panels = {a.panel_key(c): dict(page=1, ref="a", subject="Fruit",
                                      footnotes={"Sales": "Revenue in ₹ crore"})}
        items = {"1": dict(text="Fruit\nSales\nPear")}
        cells = a.prepare(items, {"1": c}, {a.group(c): ["1"]}, {}, panels)
        self.assertEqual(cells, {"{1.1.1}": "₹-8 crore", "{1.1.2}": "4%"})

    def test_claim_scope(self):
        items = {"1": dict(text="The orchard grew."), "2": dict(text="The company")}
        claims = [dict(text="The orchard grew.", evidence=["1"])]
        self.assertEqual(a.resolve_claims(claims, items, {}, {})["citations"], ["1"])
        for refs in ([], ["2"], ["7"]):
            with self.assertRaises(ValueError):
                a.resolve_claims(claims + [dict(text="Fruit sold.", evidence=refs)], items, {}, {})
        with self.assertRaises(ValueError):
            a.resolve_claims(claims + [dict(text="Yield {2.1.1}", evidence=["1"])],
                             items, {"{2.1.1}": "8%"}, {})


class ReadingTests(unittest.TestCase):
    def test_source_bound_readings(self):
        row = dict(pdf_page=1, page_digest="a", text="ABC and ABCD", grid=None)
        note = dict(digest=a.review_digest(row), acronym=["ABC", "ABBC"])
        item = dict(text=row["text"])
        a.apply_review({"1": item}, {"1": row}, {}, {"1": note})
        self.assertEqual(item["text"], "ABBC and ABCD")
        self.assertEqual(row["text"], "ABC and ABCD")
        with self.assertRaises(ValueError):
            a.apply_review({"1": item}, {"1": dict(row, pdf_page=2)}, {}, {"1": note})

    def test_direction_needs_review(self):
        c = grid("Fruit", 1, ["Name", "Change (% pts)"], [["Pear", "3"]])
        c["text"] = "Fruit\nPear | 3"
        note = dict(digest=a.review_digest(c), changes={"1.1": "increase"})
        def prepared():
            return a.prepare({"1": dict(text=c["text"])}, {"1": c}, {a.group(c): ["1"]}, {}, reviews={"1": note})
        self.assertEqual(prepared()["{1.1.1}"], "+3 percentage points (reviewed increase)")
        note["changes"]["1.1"] = "decrease"
        with self.assertRaises(ValueError):
            prepared()
