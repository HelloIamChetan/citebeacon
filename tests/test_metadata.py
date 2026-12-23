"""Metadata contracts on fictional, project-contained inspection artifacts."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
import io
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import unittest
from unittest.mock import patch

import pymupdf

from insurance_rag import metadata
from insurance_rag.__main__ import main
from insurance_rag.inspection_artifacts import ROOT, InspectionError, digest
from insurance_rag.page_inspection import inspect_run


class MetadataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = ROOT / 'outputs' / 'metadata' / 'verification'
        scratch.mkdir(parents=True, exist_ok=True)
        cls.root = Path(tempfile.mkdtemp(prefix='contracts-', dir=scratch))
        cls.source = cls.root / 'fictional.pdf'
        with pymupdf.open() as doc:
            page = doc.new_page()
            texts = [
                'Aurora Health Policy - Policy Wording',
                'Insurer: Aurora General Insurance Limited (formerly known as Blue Insurance Ltd.)',
                'Insurer: Aurora Insurance House',
                'Insurer: Aurora Brand',
                'Product name: Aurora Health',
                'UIN: FICHLIP12345V012627 (replaces FICHLIP02345V012526)',
                'Version: 3.1',
                'Effective date: 2026-11-24',
                'Publication date: 03/04/2026',
                '2.1.10',
                '2025-11-24',
            ]
            for index, text in enumerate(texts):
                page.insert_text((35, 50 + 28 * index), text)
            # Separate columns at the same height must not form a label/value pair.
            page.insert_text((35, 390), 'Issue date:')
            page.insert_text((380, 390), '2026-10-01')
            second = doc.new_page()
            second.insert_text((35, 50), 'UIN: BADHLIP12345V012627', color=(1, 1, 1))
            second.insert_text((35, 90), 'Revision date: 24 November 2026')
            # This unexamined image alone must not cause partial execution.
            image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 30), False)
            image.clear_with(90)
            second.insert_image(pymupdf.Rect(35, 140, 155, 200), pixmap=image)
            doc.save(cls.source)
        cls.inspection = cls.root / 'inspection'
        inspect_run(cls.source, cls.inspection)
        cls.partial = cls.root / 'partial-inspection'
        inspect_run(cls.source, cls.partial, pages=[1])

    def run_metadata(self, suffix, inspection=None):
        run = self.root / 'outputs' / 'metadata' / suffix
        with patch.object(metadata, 'ROOT', self.root):
            summary = metadata.extract_metadata(self.source, inspection or self.inspection, run)
        fields = json.loads((run / 'metadata.json').read_bytes())['fields']
        return run, summary, fields

    def test_resolves_current_identity_and_keeps_historical_and_hidden_candidates(self):
        _, summary, fields = self.run_metadata('identity')
        self.assertEqual(summary['execution_status'], 'complete')
        self.assertEqual(summary['inspection_status'], 'needs_inspection')
        self.assertTrue(summary['coverage']['unexamined_images'])
        self.assertEqual(fields['insurer']['value'], 'Aurora General Insurance Limited')
        self.assertIn('lower_priority_disagreement', fields['insurer']['issues'])
        self.assertEqual(fields['product_name']['value'], 'Aurora Health')
        self.assertEqual(fields['document_type']['value'], 'policy_wording')
        self.assertEqual(fields['stated_edition']['value'], '3.1')
        self.assertEqual(fields['uin']['value'], 'FICHLIP12345V012627')
        candidates = fields['uin']['candidates']
        self.assertTrue(any(c['value'] == 'FICHLIP02345V012526' and c['context'] == 'historical'
                            for c in candidates))
        hidden = [c for c in candidates if c['value'] == 'BADHLIP12345V012627']
        self.assertTrue(hidden)
        self.assertTrue(all(c['visibility'] == 'visibility_unresolved' for c in hidden))
        report = json.loads((self.inspection / 'pages.json').read_bytes())
        for candidate in candidates:
            e = candidate['evidence']
            start, end = e['offsets']
            self.assertEqual(report['pages'][e['page'] - 1][e['text_field']][start:end], candidate['text'])

    def test_dates_require_roles_geometry_and_unambiguous_values(self):
        _, _, fields = self.run_metadata('dates')
        dates = fields['document_dates']['roles']
        self.assertEqual(dates['effective']['value'], '2026-11-24')
        self.assertEqual(dates['revision']['value'], '2026-11-24')
        self.assertEqual(dates['issue']['status'], 'missing')
        self.assertEqual(dates['publication']['status'], 'missing')
        self.assertIn('date_unresolved', dates['publication']['issues'])
        self.assertNotIn('2.1.10', {c['text'] for c in fields['document_dates']['candidates']})
        self.assertNotIn('2025-11-24', {c['text'] for c in fields['document_dates']['candidates']})

    def test_partial_and_full_runs_reuse_same_receipt(self):
        partial, summary, fields = self.run_metadata('partial-result', self.partial)
        self.assertEqual(summary['execution_status'], 'partial')
        self.assertIn({'code': 'not_all_pages_examined', 'pages': [2]}, fields['uin']['issues'])
        complete, summary, fields = self.run_metadata('complete-result')
        self.assertEqual(summary['execution_status'], 'complete')
        receipt = (complete / 'receipt.json').read_bytes()
        self.assertEqual(receipt, (partial / 'receipt.json').read_bytes())
        self.assertEqual(fields['internal_version']['status'], 'generated')
        manifest = json.loads((complete / 'manifest.json').read_bytes())
        self.assertEqual(manifest['receipt_sha256'], digest(receipt))
        self.assertNotIn('approval', manifest)

    def test_concurrent_new_receipt_is_atomic_and_mismatch_refuses(self):
        ledger = self.root / 'concurrent' / 'receipts'
        sha = 'a' * 64
        with ThreadPoolExecutor(max_workers=6) as pool:
            receipts = list(pool.map(lambda _: metadata._receipt(ledger, sha, 21)[1], range(12)))
        self.assertEqual(len(set(receipts)), 1)
        self.assertEqual(len(list(ledger.glob('*.json'))), 1)
        with self.assertRaisesRegex(InspectionError, 'Receipt ledger mismatch'):
            metadata._receipt(ledger, sha, 22)

    def test_different_pdf_cannot_reuse_inspection(self):
        wrong = self.root / 'wrong.pdf'
        wrong.write_bytes(self.source.read_bytes() + b'\n')
        output = self.root / 'outputs' / 'metadata' / 'wrong-result'
        with patch.object(metadata, 'ROOT', self.root):
            with self.assertRaisesRegex(InspectionError, 'does not match'):
                metadata.extract_metadata(wrong, self.inspection, output)
        self.assertFalse(output.exists())

    def test_modified_artifact_and_incompatible_policy_are_refused(self):
        inspection = self.root / 'modified-inspection'
        shutil.copytree(self.inspection, inspection)
        pages = inspection / 'pages.json'
        pages.write_bytes(pages.read_bytes() + b'\n')
        with self.assertRaisesRegex(InspectionError, 'artifact hash mismatch'):
            self.run_metadata('modified-result', inspection)
        self.assertFalse((self.root / 'outputs' / 'metadata' / 'modified-result').exists())
        path = inspection / 'manifest.json'
        manifest = json.loads(path.read_bytes())
        manifest['policy']['version'] = 'fictional-incompatible-policy'
        path.write_text(json.dumps(manifest), encoding='utf-8')
        with self.assertRaisesRegex(InspectionError, 'Incompatible inspection manifest'):
            self.run_metadata('incompatible-result', inspection)

    def test_extraction_failure_retains_receipt_for_retry(self):
        isolated = self.root / 'failed-then-retry'
        store = isolated / 'outputs' / 'metadata'
        failed = store / 'failed'
        with patch.object(metadata, 'ROOT', isolated):
            with patch.object(metadata, '_fields', side_effect=InspectionError('fictional failure')):
                with self.assertRaisesRegex(InspectionError, 'fictional failure'):
                    metadata.extract_metadata(self.source, self.inspection, failed)
            self.assertFalse((failed / 'manifest.json').exists())
            self.assertTrue((failed / 'failure.json').exists())
            receipt = next((store / 'receipts').glob('*.json')).read_bytes()
            retry = store / 'retry'
            metadata.extract_metadata(self.source, self.inspection, retry)
            self.assertEqual((retry / 'receipt.json').read_bytes(), receipt)

    def test_ocr_candidate_alone_is_unresolved_and_equal_rank_conflicts(self):
        candidates = {'uin': []}
        metadata._collect('UIN: FICHLIP12345V012627\n', 1, 'ocr',
                          {'artifact': 'candidate.txt'}, {}, {}, candidates,
                          [{'text': 'UIN:'}, {'text': 'FICHLIP12345V012627'}])
        first = candidates['uin'][0]
        self.assertEqual(first['evidence']['word_indices'], [1])
        self.assertEqual(metadata._resolve([first], [])['status'], 'missing')
        # Same-priority distinct visible values remain a conflict.
        left = dict(first, visibility='clear_page', issues=[])
        right = dict(left, value='FICHLIP12345V012628', normalization_key='fichlip12345v012628')
        self.assertEqual(metadata._resolve([left, right], [])['status'], 'conflicting')

    def test_combined_labels_positioned_footers_and_visible_duplicates(self):
        root = self.root / 'layout-cases'
        root.mkdir()
        source = root / 'fictional-layout.pdf'
        uin = 'FICHLIP66666V012627'
        product = 'Nimbus: Extended Care'
        with pymupdf.open() as doc:
            for separator in (':', ','):
                page = doc.new_page()
                page.insert_text((35, 50), f'Product Name: {product}{separator} Product UIN: {uin}')
                page.insert_text((35, 100), f'Insurer: Skyfern Nimbus Insurance Limited | UIN: {uin}')
                page.insert_text((35, 130), 'Effective date: 2026-11-24')
                page.insert_text((35, 180), f'Product Name: {product}{separator} Product UIN: {uin}',
                                 color=(1, 1, 1))
                page.insert_text((35, 750), f'CIN: FICTITIOUS | UIN: {uin}')
                page.insert_text((530, 750), str(page.number + 1))
            doc.save(source)
        inspection = root / 'inspection'
        inspect_run(source, inspection)
        output = root / 'outputs/metadata/result'
        with patch.object(metadata, 'ROOT', root):
            summary = metadata.extract_metadata(source, inspection, output)
        self.assertEqual(summary['inspection_status'], 'needs_inspection')
        fields = json.loads((output / 'metadata.json').read_bytes())['fields']
        self.assertEqual((fields['product_name']['status'], fields['product_name']['value']), ('explicit', product))
        self.assertEqual(fields['uin']['value'], uin)
        self.assertEqual(fields['insurer']['value'], 'Skyfern Nimbus Insurance Limited')
        self.assertEqual(fields['document_dates']['roles']['effective']['value'], '2026-11-24')
        candidates = fields['product_name']['candidates']
        self.assertTrue(any(c['visibility'] == 'visibility_unresolved' for c in candidates))
        self.assertTrue(all(e['page_line_bbox'][1] < 60 for e in fields['product_name']['evidence']))
        self.assertTrue(any(c['visibility'] == 'mapped_visible' and c['evidence']['page_line_bbox'][1] > 700
                            for c in fields['uin']['candidates']))

    def test_unseparated_second_label_is_never_part_of_resolved_value(self):
        line = 'Product Name: Nimbus Care Product UIN: FICHLIP66666V012627'
        candidates = list(metadata._line_candidates(line, '', 1))
        self.assertTrue(any(c[0] == 'product_name' and c[1] is None and c[4] == 'ambiguous_label_boundary'
                            for c in candidates))

    def test_hidden_short_name_cannot_borrow_visible_prefix(self):
        root = self.root / 'prefix-borrow'
        root.mkdir()
        source = root / 'fictional.pdf'
        with pymupdf.open() as doc:
            page = doc.new_page()
            page.insert_text((36, 70), 'Product name: Nimbus Care Gold UIN: FICHLIP12345V012627')
            page.insert_text((36, 130), 'Product name: Nimbus Care', color=(1, 1, 1))
            page.insert_text((36, 180), 'CIN: FICTITIOUS | UIN: FICHLIP12345V012627')
            page.insert_text((530, 180), '1')
            doc.save(source)
        inspection = root / 'inspection'
        inspect_run(source, inspection)
        output = root / 'outputs/metadata/result'
        with patch.object(metadata, 'ROOT', root):
            metadata.extract_metadata(source, inspection, output)
        fields = json.loads((output / 'metadata.json').read_bytes())['fields']
        product = fields['product_name']
        self.assertEqual((product['status'], product['value']), ('missing', None))
        hidden = [c for c in product['candidates'] if c['value'] == 'Nimbus Care']
        self.assertTrue(hidden)
        self.assertTrue(all(c['visibility'] == 'visibility_unresolved' for c in hidden))
        self.assertEqual(fields['uin']['value'], 'FICHLIP12345V012627')

    def test_stacked_product_titles_require_cover_position_alignment_and_visibility(self):
        cases = (
            ('wording', 'POLICY WORDINGS', 78, 96, 0, False, True),
            ('cis', 'CUSTOMER INFORMATION SHEET', 92, 122, 0, False, True),
            ('misaligned', 'POLICY WORDINGS', 78, 96, -180, False, False),
            ('body', 'POLICY WORDINGS', 360, 378, 0, False, False),
            ('hidden', 'POLICY WORDINGS', 78, 96, 0, True, False),
        )
        for name, heading, name_y, title_y, shift, hidden, expected in cases:
            with self.subTest(name=name):
                root = self.root / f'cover-{name}'
                root.mkdir()
                source = root / 'fictional.pdf'
                with pymupdf.open() as doc:
                    page = doc.new_page()
                    for text, y, dx, color in (
                            ('NIMBUS CARE', name_y, shift, (1, 1, 1) if hidden else (0, 0, 0)),
                            (heading, title_y, 0, (0, 0, 0))):
                        x = (page.rect.width - pymupdf.get_text_length(text, fontsize=12)) / 2 + dx
                        page.insert_text((x, y), text, fontsize=12, color=color)
                    doc.save(source)
                inspection = root / 'inspection'
                inspect_run(source, inspection)
                output = root / 'outputs/metadata/result'
                with patch.object(metadata, 'ROOT', root):
                    metadata.extract_metadata(source, inspection, output)
                result = json.loads((output / 'metadata.json').read_bytes())['fields']['product_name']
                self.assertEqual(result['value'], 'NIMBUS CARE' if expected else None)
                self.assertEqual(result['status'], 'inferred' if expected else 'missing')
                if expected:
                    page = json.loads((inspection / 'pages.json').read_bytes())['pages'][0]
                    for evidence in result['evidence']:
                        text = page[evidence['text_field']]
                        start, end = evidence['heading_offsets']
                        self.assertEqual(text[start:end], heading)
                        self.assertLess(evidence['page_line_bbox'][3], evidence['heading_bbox'][3])

    def test_post_manifest_failure_overrides_manifest_and_retry_preserves_receipt(self):
        failed = self.root / 'outputs/metadata/post-manifest-failure'
        original_finish = metadata.finish

        def fail_after_manifest(*args):
            original_finish(*args)
            raise OSError('directory sync failure after rename')

        with patch.object(metadata, 'ROOT', self.root), patch.object(metadata, 'finish', fail_after_manifest):
            with self.assertRaisesRegex(OSError, 'sync failure'):
                metadata.extract_metadata(self.source, self.inspection, failed)
        self.assertTrue((failed / 'manifest.json').is_file())
        self.assertTrue((failed / 'failure.json').is_file())
        with self.assertRaisesRegex(InspectionError, 'publication failed'):
            metadata.verify_metadata_run(failed)
        retry, _, _ = self.run_metadata('retry-after-sync-error')
        self.assertEqual((failed / 'receipt.json').read_bytes(), (retry / 'receipt.json').read_bytes())
        self.assertEqual(metadata.verify_metadata_run(retry)['execution_status'], 'complete')
        with (retry / 'metadata.json').open('ab') as artifact:
            artifact.write(b'\n')
        with self.assertRaisesRegex(InspectionError, 'artifact hash mismatch'):
            metadata.verify_metadata_run(retry)

    def test_directory_sync_and_failure_marker_double_fault_is_uncommitted(self):
        suffix = 'double-publication-fault'
        failed = self.root / 'outputs/metadata' / suffix
        sync, write = os.fsync, metadata.write_json

        def fail_sync(fd):
            if (failed / 'manifest.json').exists() and stat.S_ISDIR(os.fstat(fd).st_mode):
                raise OSError('fictional post-rename directory sync failure')
            sync(fd)

        def fail_marker(path, payload):
            if path == failed / 'failure.json':
                raise OSError('fictional failure marker write failure')
            write(path, payload)

        argv = ['insurance_rag', 'metadata', '--pdf', str(self.source),
                '--inspection-run', str(self.inspection), '--output', str(failed)]
        stderr = io.StringIO()
        with (patch.object(metadata, 'ROOT', self.root), patch.object(os, 'fsync', fail_sync),
              patch.object(metadata, 'write_json', fail_marker), patch('sys.argv', argv), redirect_stderr(stderr)):
            self.assertEqual(main(), 2)
        self.assertIn('could not mark its output', stderr.getvalue())
        self.assertNotIn('Traceback', stderr.getvalue())
        self.assertTrue((failed / 'manifest.json').is_file())
        self.assertFalse((failed / 'failure.json').exists())
        self.assertFalse((failed / 'published.json').exists())
        with self.assertRaisesRegex(InspectionError, 'uncommitted'):
            metadata.verify_metadata_run(failed)
        retry, _, _ = self.run_metadata('retry-after-double-fault')
        self.assertEqual((failed / 'receipt.json').read_bytes(), (retry / 'receipt.json').read_bytes())
        self.assertEqual(metadata.verify_metadata_run(retry)['execution_status'], 'complete')
        marker = retry / 'published.json'
        marker.write_text(json.dumps({'manifest_sha256': '0' * 64}), encoding='utf-8')
        with self.assertRaisesRegex(InspectionError, 'marker does not match'):
            metadata.verify_metadata_run(retry)

    def test_malformed_geometry_is_rejected_before_creating_output(self):
        inspection = self.root / 'bad-geometry'
        shutil.copytree(self.inspection, inspection)
        path = inspection / 'pages.json'
        report = json.loads(path.read_bytes())
        report['pages'][1]['observations'][0]['bbox'] = [20, 50, 'bad', 70]
        path.write_text(json.dumps(report), encoding='utf-8')
        manifest = inspection / 'manifest.json'
        record = json.loads(manifest.read_bytes())
        record['artifacts']['pages.json'] = digest(path.read_bytes())
        manifest.write_text(json.dumps(record), encoding='utf-8')
        self.assert_cli_failure(inspection, 'geometry-output', 'Malformed inspection geometry', marked=False)

    def test_unexpected_exception_is_marked_and_never_exits_partial(self):
        with patch.object(metadata, '_fields', side_effect=AssertionError('fictional unexpected failure')):
            self.assert_cli_failure(self.inspection, 'unexpected-output', 'fictional unexpected failure', marked=True)

    def assert_cli_failure(self, inspection, suffix, diagnostic, *, marked):
        output = self.root / 'outputs/metadata' / suffix
        argv = ['insurance_rag', 'metadata', '--pdf', str(self.source),
                '--inspection-run', str(inspection), '--output', str(output)]
        stderr = io.StringIO()
        with patch.object(metadata, 'ROOT', self.root), patch('sys.argv', argv), redirect_stderr(stderr):
            self.assertEqual(main(), 2)
        self.assertIn(diagnostic, stderr.getvalue())
        self.assertNotIn('Traceback', stderr.getvalue())
        self.assertFalse((output / 'manifest.json').exists())
        self.assertEqual((output / 'failure.json').is_file(), marked)
        self.assertEqual(output.exists(), marked)


if __name__ == '__main__':
    unittest.main()
