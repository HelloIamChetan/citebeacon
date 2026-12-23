"""Local public-pilot boundary checks with synthetic inputs and no provider calls."""
from pathlib import Path
import unittest
from unittest.mock import patch

from insurance_rag import public_policy as pp, learning_embeddings as le
from insurance_rag.attached_answer_cli import pilot_attachments
from insurance_rag.luna_answers import LunaAdapter
from insurance_rag.vector_builds import build_purpose, PURPOSE


class PublicPolicyTests(unittest.TestCase):
    def test_pins_are_independent_and_the_filename_cannot_authorize_a_copy(self):
        packet = le.canonical({'pages': ['example'] * 49})
        source = b'\n'.join([b'example'] * 49)
        contents = {pp.SOURCE:source, pp.PDF:b'fictional PDF', pp.PACKET:packet}
        with patch.multiple(pp, PDF_SHA=le.sha(contents[pp.PDF]), TEXT_SHA=le.sha(source),
                            PACKET_SHA=le.sha(packet)), patch.object(Path, 'read_bytes', lambda path: contents[path]):
            self.assertEqual(pp.source(pp.SOURCE)[1], source)
            with self.assertRaises(ValueError):
                pp.source(le.ROOT / pp.SOURCE.name)
            for dependency in contents:
                with self.subTest(dependency=dependency), patch.dict(contents, {dependency:b'changed'}):
                    with self.assertRaises(ValueError):
                        pp.source(pp.SOURCE)

    def test_public_and_fictional_attachment_scopes_do_not_mix(self):
        sample = le.ROOT / 'docs/test docs/fictional_health_policy.txt'
        with patch.object(pp, 'source', return_value=(pp.SOURCE,b'approved','approved')), \
                patch.object(pp, 'TEXT_SHA', le.sha(b'approved')):
            pair = (pp.SOURCE, Path('target'))
            self.assertEqual(pilot_attachments([pair])[0]['display_name'], pp.EDITION)
            for other in (pair, (sample, Path('target'))):
                with self.assertRaises(ValueError):
                    pilot_attachments([pair, other])
            item = {'source_sha256':pp.TEXT_SHA, 'source':str(pp.SOURCE), 'chunker':pp.CHUNKER}
            self.assertEqual(build_purpose([item]), pp.PURPOSE)
            with self.assertRaises(ValueError):
                build_purpose([item,item])
            self.assertEqual(build_purpose([{'source_sha256':le.sha(b'fictional')}]), PURPOSE)

    def test_joined_coordinates_split_page_and_label_integrity(self):
        blocks = ['first\n', 'second\n', 'last']
        rows = []
        offset = 0
        for i, block in enumerate(blocks):
            rows.append(dict(ordinal=i, start=offset, end=offset+len(block), text=block,
                             section=pp.label(1,i+1,2) if i<2 else pp.label(2,1,1)))
            offset += len(block)
        digest = le.sha(le.canonical([[1,6],[1,7],[2,4]]))
        with patch.object(pp,'pages',return_value=['first\nsecond\n','last']), patch.object(pp,'LAYOUT_SHA',digest):
            pp.verify_passages(rows)
            for changed in [rows[:-1], rows[::-1], [dict(rows[0],section='page 2'),*rows[1:]],
                            [dict(rows[0],text='other\n'),*rows[1:]]]:
                with self.assertRaises(ValueError):
                    pp.verify_passages(changed)

    def test_larger_budget_only_renders_pinned_passages(self):
        standard = LunaAdapter(propose_instructions='Read all.')
        public = LunaAdapter(propose_instructions='Read all.',public_transcript=True)
        self.assertFalse(standard.fits('propose','x'*32769))
        self.assertTrue(public.fits('propose','x'*160000))
        self.assertFalse(public.fits('propose','x'*(224*1024+1)))
        with self.assertRaises(ValueError):
            public.render('propose',le.canonical({'passages':[{'source_sha256':le.sha(b'other')}]}))
