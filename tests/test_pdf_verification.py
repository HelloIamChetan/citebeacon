"""Fictional evidence and withheld claims in the offline magazine verifier."""
import unittest
from unittest.mock import patch

from insurance_rag.pdf_reader.verification import Reading, check, read_page

TEXT = "The garden club donated seedlings to the local school."


def line(text, y=.1, x=.1, confidence=1):
    return dict(text=text, box=[x, y, x + .31, y + .02], confidence=confidence)


def record(text=TEXT, **kwargs):
    c = dict(chunk_id="x", ordinal=1, pdf_page=1, page_digest="p", role="review_only",
             type="prose", method="openai_vision", text_digest="t", metadata_digest="m",
             text=text, grid=None, quality_flags=["review_only", "unassigned_article"])
    return {**c, **kwargs}


class VerificationTests(unittest.TestCase):
    def test_local_reading_can_support_a_sentence_without_inheriting_an_article(self):
        lines = [line("The garden club donated"), line("seedlings to the local school.", .125)]
        c = record("A separate sentence was missing. " + TEXT)
        row = check(c, Reading(lines, {}))
        self.assertEqual(row["status"], "partial")
        evidence, = row["sentences"]
        self.assertEqual(evidence["local_page_text"], TEXT)
        self.assertEqual(c["text"][evidence["start"]:evidence["end"]], TEXT)
        self.assertEqual(len(evidence["lines"]), 2)
        self.assertNotIn("article", row)

    def test_no_jump_or_ambiguous_match(self):
        first = line("The garden club donated")
        tail = "seedlings to the local school."
        for lines in ([first, line(tail, .125, .55)], [first, line(tail, .21)],
                      [first, line("instead of selling", .122), line(tail, .145)],
                      [line(TEXT), line(TEXT, .3)], [line(TEXT, confidence=.79)],
                      [line(TEXT.replace("donated", "do- nated"))]):
            with self.subTest(lines=lines):
                self.assertEqual(check(record(), Reading(lines, {}))["status"], "unresolved")

    def test_text_agreement_is_separate_from_eligibility(self):
        for text, flags in [(TEXT.replace("seedlings", "30 seedlings"), []),
                            (TEXT, ["incomplete_transcription"]), (TEXT, ["possible_chart_or_table"])]:
            row = check(record(text, quality_flags=flags), Reading([line(text)], {}))
            self.assertEqual(row["status"], "whole")
            self.assertNotIn("local_page_text", row["sentences"][0])
        row = check(record(), Reading([line("It was unclear whether " + TEXT)], {}))
        self.assertEqual(row["sentences"][0]["status"], "uncertain_start")

    def test_native_location_and_grid_association(self):
        reading = Reading([line(TEXT)], dict(width=100, height=100))
        c = record(method="native", slices=[dict(box=[60, 60, 90, 90])])
        self.assertEqual(check(c, reading)["status"], "unresolved")
        c["slices"][0]["box"] = [9, 9, 42, 13]
        self.assertEqual(check(c, reading)["status"], "whole")
        grid = dict(columns=[], rows=[[dict(text="22%", status="read", sign_unverified=False)]])
        row = check(record(grid=grid, type="table"), Reading([line("22%")], {}))
        self.assertEqual(row["cell_matches"], [[0, 0]])
        self.assertEqual(row["status"], "unresolved")

    def test_missing_sign_status_never_confirms_a_native_cell(self):
        grid = dict(columns=[], rows=[[dict(text="12", status="read", kind="number")]])
        row = check(record(grid=grid, type="table", method="native"), Reading([line("12")], {}))
        self.assertEqual(row["cell_matches"], [])
        self.assertEqual(row["status"], "unresolved")

    @patch("insurance_rag.pdf_reader.verification.isolation.run")
    def test_wrong_image_and_malformed_observation(self, run):
        page = dict(page=1, method="openai_vision", api=dict(image_sha256="expected"))
        for data, gap in [(b'{"image":"wrong"}', "image_mismatch"),
                          (b'{"image":"expected","lines":[]}', "invalid_or_empty_ocr")]:
            run.return_value = data, "worker"
            self.assertEqual(read_page(b"", {}, "worker", page), (None, dict(gap=gap)))
