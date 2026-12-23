"""Focused checks of magazine partition and inheritance with fictional inputs."""
import unittest

from insurance_rag.pdf_reader.chunks import build, row_groups, TARGET, ENTITY_RECIPE


def article(name, author):
    def field(value):
        return dict(status="verified" if value else "missing", value=value, id=str(value))
    return dict(id=name, pages=[1], inferred_pages=[], suggested_authors=None,
                fields=dict(title=field(name), authors=field(author), subtitle=field(None), category=field(None)))


def issue():
    page = dict(page=1, text="", method="native", status="ready", flags=[], api=None,
                printed_label="5", classification=dict(regions=[]), excluded=[], blocks=[],
                figures=[], structures=[])
    for i, (name, text) in enumerate([("Gardens", "Rose. " * 300), ("Gardens", "Water well."),
                                     ("Books", "Read about planting.")]):
        start = len(page["text"])
        page["text"] += text + "\n"
        box = [1, i * 10, 90, i * 10 + 9]
        page["blocks"].append(dict(id=str(i), start=start, end=start + len(text), article=name,
                                   section=None, method="native", type="paragraph", text=text,
                                   lines=[dict(box=box)], box=box))
    return dict(pages=[page], continuations=[], articles=[article("Gardens", ["Mira"]), article("Books", None)],
                fields={"publication": dict(status="review_only", value="Journal")}, sections=[],
                parse_id="parse", version="v", collection="local", source_sha256="source")


class MagazineChunks(unittest.TestCase):
    def test_named_prose_and_rows(self):
        doc = issue()
        page = doc["pages"][0]
        text = ("Orchard Fund rose. It held cash. Birch Fund fell. "
                "Orchard Fund beat Birch Fund. Meadow Works grew. Oak Ltd declined.")
        page.update(text=text, blocks=page["blocks"][:1])
        page["blocks"][0].update(text=text, end=len(text))

        def cell(name):
            return dict(text=name, status="read" if name else "unread")

        page["figures"] = [dict(type="table", title="Holdings", notes=["By value"],
                                columns=[cell("Fund"), cell("Company name")],
                                rows=[[cell("Spruce"), cell("Meadow Works")],
                                      [cell(None), cell(None)]])]
        records, _ = build(doc, recipe=ENTITY_RECIPE)
        self.assertEqual([[tag["name"] for tag in c["entities"]] for c in records],
                         [["Orchard Fund"], ["Birch Fund"], ["Orchard Fund", "Birch Fund"],
                          ["Meadow Works"], ["Oak Ltd"], ["Spruce", "Meadow Works"], []])
        self.assertEqual("".join(c["text"] for c in records if not c["grid"]), text)
        self.assertTrue(all(not c["next_chunk_id"] for c in records))
        self.assertEqual([c["grid"]["row_start"] for c in records if c["grid"]], [0, 1])
        self.assertEqual([t["kind"] for t in records[-2]["entities"]], ["fund", "stock"])
        for c in records:
            for tag in c["entities"]:
                self.assertEqual(c["text"][tag["start"]:tag["end"]], tag["name"])
        self.assertEqual(records, build(doc, recipe=ENTITY_RECIPE)[0])

    def test_mixed_subjects(self):
        from insurance_rag.pdf_reader.entities import Catalog, field_names
        from insurance_rag.pdf_reader.magazine_index import diverse_top
        self.assertEqual(list(field_names("Orchard Fund and Birch Fund")), ["Orchard Fund", "Birch Fund"])
        self.assertEqual(list(field_names("Meadow / Spruce")), ["Meadow", "Spruce"])
        catalog = Catalog([], None)
        self.assertFalse(catalog.tags("The fund rose. Large Cap Fund"))
        text = "Orchard Fund and\nBirch Fund fell."
        self.assertEqual(list(catalog.spans(text, [text.index("Birch")])), [(0, len(text))])
        self.assertEqual(diverse_top(range(31), dict.fromkeys(range(30), "table"))[:3], [0, 30, 1])

    def test_split_rejoin_and_byline_boundary(self):
        doc = issue()
        records, coverage = build(doc)
        self.assertEqual(len(coverage["0"]), 3)
        self.assertTrue(all(c["token_count"] <= TARGET for c in records))
        self.assertEqual(records[0]["next_chunk_id"], records[1]["chunk_id"])
        self.assertIsNone(records[-2]["next_chunk_id"])
        self.assertIsNone(records[-1]["article"]["fields"]["authors"]["value"])
        self.assertEqual(records[-1]["search_preview"], "Books\nRead about planting.")
        self.assertEqual(records, build(doc)[0])

    def test_inference_and_promotion_break(self):
        doc = issue()
        page = doc["pages"][0]
        page["classification"]["regions"] = [dict(box=[0, 9, 100, 10])]
        page["blocks"][-1].update(article=None, inferred_article="Gardens")
        doc["articles"][0]["inferred_pages"] = [1]
        records, _ = build(doc)
        self.assertEqual(records[-2]["text"], "Water well.")
        self.assertIsNone(records[-2]["previous_chunk_id"])
        self.assertIsNone(records[-1]["article"])
        self.assertIsNone(records[-1]["search_preview"])
        self.assertEqual(records[-1]["role"], "review_only")

    def test_rows_repeat_header_keep_gaps(self):
        grid = dict(columns=[dict(text="Year", status="read"), dict(text="Rain", status="read")],
                    rows=[[dict(status="read", text=str(i)), dict(status="unread", text=None)]
                          for i in range(90)], notes=[])
        parts = list(row_groups(grid))
        self.assertGreater(len(parts), 1)
        self.assertEqual([i for start, end, _ in parts for i in range(start, end)], list(range(90)))
        self.assertTrue(all(text.startswith("Year | Rain\n") and "[unread]" in text for _, _, text in parts))

    def test_mixed_layout_respects_ad_boundary(self):
        from insurance_rag.pdf_reader.chunks import can_pack
        page = issue()["pages"][0]
        left, right = page["blocks"][:2]
        left["text"], right["text"] = "Flowers need", "regular watering."
        page["classification"]["regions"] = [dict(box=[100, 9, 130, 10])]
        self.assertTrue(can_pack(page, left, right))
        page["classification"]["regions"].append(dict(box=[10, 9, 50, 10]))
        self.assertFalse(can_pack(page, left, right))

    def test_column_continuation_requires_geometry_and_open_sentence(self):
        from insurance_rag.pdf_reader.chunks import can_pack
        page = issue()["pages"][0]
        anchor, left, right = page["blocks"]
        left.update(text="A plant needs", order=1, box=[1, 10, 90, 40],
                    lines=[dict(box=[1, y, 90, y + 9]) for y in (10, 20, 30)])
        right.update(article="Gardens", text="water.", lines=[dict(box=[100, 0, 175, 9])])
        self.assertTrue(can_pack(page, left, right))
        page["excluded"] = [("line", [1, 40, 90, 49])]
        self.assertFalse(can_pack(page, left, right))
        page["excluded"] = []
        left["text"] = "The end."
        self.assertFalse(can_pack(page, left, right))

    def test_heading_navigation_never_assigns_grid_author(self):
        from insurance_rag.pdf_reader.chunks import reading_links
        doc = issue()
        page = doc["pages"][0]
        page["blocks"][1]["type"] = "heading"
        page["figures"] = [dict(title="Water well.", type="vision_table", status="review_only",
                                columns=[dict(text="Rain", status="read")], notes=[],
                                rows=[[dict(text="2", status="read")]])]
        records, _ = build(doc)
        self.assertIn("Gardens", reading_links(doc, records)[records[-1]["ordinal"]][0])
        self.assertIsNone(records[-1]["article"])
        self.assertIsNone(records[-1]["inferred_article"])
        page["figures"] *= 2
        self.assertFalse(reading_links(doc, build(doc)[0]))

    def test_continuation_skips_trailing_grid_labels(self):
        from insurance_rag.pdf_reader.chunks import reading_links
        doc = issue()
        doc["continuations"] = [dict(status="inferred", rule="sentence_fragment",
                                     source_blocks=["0", "1"], target_blocks=["2"])]
        records, _ = build(doc)
        source = records[0]
        source["slices"] = [dict(block="0")]
        label = dict(source, slices=[dict(block="1")], ordinal=2, role="fragment")
        target = dict(source, slices=[dict(block="2")], ordinal=3, pdf_page=2)
        links = reading_links(doc, [source, label, target])
        self.assertEqual(set(links), {1, 3})
        self.assertIn("#0001", links[3][0])
