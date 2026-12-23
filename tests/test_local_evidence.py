"""Fictional checks for the four Phase 2.5 refinements and comparison gate."""
import unittest

from insurance_rag.pdf_reader import local_evidence as local
from insurance_rag.pdf_reader.refine_verification import compare_page
from insurance_rag.pdf_reader.verification import Reading, check
from tests.test_pdf_verification import line, record, TEXT


def examine(text, native=False, confidence=1, observed=None):
    part = dict(block="b", start=0, end=len(text), box=[9, 9, 42, 13])
    block = dict(id="b", type="paragraph", start=0, text=text, lines=[part])
    page = dict(width=100, height=100, blocks=[block], excluded=[])
    reading = Reading([line(observed or text, confidence=confidence)], page)
    c = record(text, slices=[part], quality_flags=["incomplete_transcription"],
               method="native" if native else "openai_vision")
    row = check(c, reading)
    local.refine([c], [row], reading)
    return row


class LocalEvidenceTests(unittest.TestCase):
    def test_local_paragraph_and_predecessor(self):
        self.assertEqual(examine(TEXT)["eligible"], 1)
        self.assertFalse(examine(TEXT, observed="Unclear whether " + TEXT)["eligible"])

    def test_signed_financial_text_needs_native_positions(self):
        text = "The fictional store reported a margin of −12.5% in FY26."
        self.assertEqual(examine(text)["sentences"][0]["status"], "numeric_agreement")
        self.assertEqual(examine(text, True)["sentences"][0]["literals"][0]["text"], "−12.5%")
        self.assertFalse(examine(text, True, .90)["eligible"])
        self.assertFalse(examine(text, True, observed=text.replace("−", ""))["eligible"])
        self.assertFalse(examine(text.replace("−", "− "), True)["eligible"])
        self.assertFalse(examine(text.replace("%", "%¹"), True)["eligible"])

    def test_same_page_title_and_no_inferred_link(self):
        article = dict(id="a", fields={"title": dict(id="t", value="Garden news")}, pages=[1])
        group = [record("Garden news", type="title", article=article),
                 record("Seedlings", type="heading", article=article)]
        reading = Reading([line("Garden news", confidence=.90), line("Seedlings", .3)],
                          dict(width=100, height=100, excluded=[]))
        rows = [check(c, reading) for c in group]
        local.refine(group, rows, reading)
        self.assertEqual(rows[1]["article_link"]["article"], "a")
        group[1]["inferred_article"] = "a"
        rows = [check(c, reading) for c in group]
        local.refine(group, rows, reading)
        self.assertNotIn("article_link", rows[1])
        self.assertIn("label_wording", rows[1])

    def test_table_needs_header_path_and_sign(self):
        def cell(s, x, y, kind="label"):
            return dict(text=s, status="read", kind=kind, sign_unverified=False,
                        evidence=[dict(box=[x, y, x+.31, y+.02])])
        grid = dict(title="Season", row_start=0, notes=[], ref="f",
                    columns=[cell("Item", .1, .2), cell("FY26", .6, .2)],
                    rows=[[cell("Growth (%)", .1, .3), cell("-12", .6, .3, "number")]])
        lines = [line("Season", .1), line("FY26", .2, .6), line("Growth (%)", .3), line("-12", .3, .6)]
        def hits():
            reading = Reading(lines, dict(width=1, height=1, excluded=[]))
            return local.table_cells(record(method="native", grid=grid), reading, [grid])[0]
        self.assertEqual(hits()[0]["status"], "native_cell")
        grid["rows"][0][1]["sign_unverified"] = True
        self.assertEqual(hits()[0]["status"], "cell_agreement")
        lines.append(line("First half", .15, .6))
        self.assertEqual(hits(), [])

    def test_mismatched_baseline_aborts(self):
        with self.assertRaisesRegex(ValueError, "drift"):
            compare_page([record()], None, {}, {}, [{}])
