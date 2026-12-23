"""Focused contract checks for product text-file chunking; all calls are local."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from insurance_rag.chunking import Chunk, ChunkingError, chunk_text, token_count, verify_coverage

ROOT = Path(__file__).resolve().parents[1]


class TextChunkingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        parent = ROOT / 'test-results' / 'text-chunking-v1'
        parent.mkdir(parents=True, exist_ok=True)
        # Retain scratch on success/failure; never delete existing evidence.
        cls.scratch = Path(tempfile.mkdtemp(prefix='focused-', dir=parent))

    def bodies(self, text, limit=256):
        chunks = chunk_text(text, limit)
        self.assertEqual(''.join(text[c.start:c.end] for c in chunks), text)
        for c in chunks:
            self.assertTrue(c.oversized_heading or token_count(text[c.start:c.end]) <= limit)
        return [text[c.start:c.end] for c in chunks]

    def source(self, raw):
        path = self.scratch / f'{self._testMethodName}.data'
        path.write_bytes(raw)
        return path

    def cli(self, path, *options):
        return subprocess.run([sys.executable, '-B', '-m', 'insurance_rag', 'chunks',
                               '--source', str(path), *options], cwd=ROOT,
                              capture_output=True, text=True)

    def test_policy_has_intro_and_eight_intact_sections(self):
        text = (ROOT / 'docs/test docs/fictional_health_policy.txt').read_bytes().decode()
        bodies = self.bodies(text)
        self.assertEqual(len(bodies), 9)
        for i, body in enumerate(bodies[1:], 1):
            self.assertTrue(body.startswith(f'{i}. '))
        self.assertEqual(chunk_text(text), chunk_text(text))

    def test_sections_never_merge_and_whitespace_intro_attaches(self):
        self.assertEqual(self.bodies('\n\n1. FIRST\nOne.\n\n2. SECOND\nTwo.\n'),
                         ['\n\n1. FIRST\nOne.\n\n', '2. SECOND\nTwo.\n'])

    def test_greedy_mixed_units_and_trailing_whitespace(self):
        text = '# TITLE\nOne two three. Four five six.\n\nTail.\n'
        self.assertEqual(self.bodies(text, 6),
                         ['# TITLE\nOne two three. ', 'Four five six.\n\nTail.\n'])

    def test_heading_does_not_force_split_of_fitting_paragraph(self):
        self.assertEqual(self.bodies('# H\na b c d\n', 4), ['# H\n', 'a b c d\n'])

    def test_unpunctuated_fallback_and_decimal(self):
        self.assertEqual(self.bodies('alpha beta gamma delta epsilon', 2),
                         ['alpha beta ', 'gamma delta ', 'epsilon'])
        self.assertEqual(self.bodies('Cost 2.5 lakh. Next.', 7),
                         ['Cost 2.5 lakh. ', 'Next.'])

    def test_oversized_heading_is_kept_and_flagged(self):
        text = '1. VERY LONG HEADING\nbody words here'
        chunks = chunk_text(text, 2)
        self.assertEqual(self.bodies(text, 2)[0], '1. VERY LONG HEADING\n')
        self.assertTrue(chunks[0].oversized_heading)
        self.assertFalse(any(c.oversized_heading for c in chunks[1:]))

    def test_line_endings_unicode_bom_and_ordinary_separators(self):
        for newline in ('\n', '\r', '\r\n'):
            text = '\ufeff1. Café' + newline + 'हिंदी é e\u0301.' + newline * 2 + '2. End' + newline
            bodies = self.bodies(text, 3)
            self.assertEqual(bodies[0], '\ufeff1. Café' + newline)
            for c in chunk_text(text, 3):
                self.assertNotEqual(text[c.end - 1:c.end + 1], '\r\n')
        # Form feed / Unicode separators do not create heading lines.
        self.assertEqual(len(self.bodies('Intro\f1. Title\u20282. Other')), 1)

    def test_empty_whitespace_and_invalid_budgets(self):
        self.assertEqual(chunk_text(''), [])
        self.assertEqual(self.bodies(' \t\r\n\n'), [' \t\r\n\n'])
        for value in (0, -1, True, 2.5, '2', None):
            with self.assertRaises(ChunkingError):
                chunk_text('text', value)

    def test_named_invariant_errors_under_optimized_python(self):
        with self.assertRaises(ChunkingError):
            verify_coverage('abc', [Chunk(1, 3)])
        code = """from insurance_rag.chunking import *
try:
    verify_coverage('abc', [Chunk(0, 2)])
except ChunkingError:
    pass
else:
    raise SystemExit('coverage invariant disabled')
"""
        proc = subprocess.run([sys.executable, '-B', '-O', '-c', code], cwd=ROOT,
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_cli_report_identity_and_source_preservation(self):
        raw = b'1. TITLE\r\nText remains.\r\n'
        path = self.source(raw)
        proc = self.cli(path)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual(report['source_sha256'], hashlib.sha256(raw).hexdigest())
        self.assertEqual(report['source_bytes'], len(raw))
        self.assertEqual(report['decoded_chars'], len(raw.decode()))
        self.assertEqual(report['chunker'], 'product-text-1.1')
        self.assertTrue(report['unicode_version'])
        self.assertEqual(''.join(c['text'] for c in report['chunks']), raw.decode())
        self.assertEqual(path.read_bytes(), raw)
        flagged = self.cli(path, '--max-tokens', '1')
        self.assertEqual(flagged.returncode, 0, flagged.stderr)
        self.assertTrue(json.loads(flagged.stdout)['chunks'][0]['oversized_heading'])

    def test_cli_encodings_and_error_outcomes(self):
        path = self.source('Café\r\n'.encode('cp1252'))
        valid = self.cli(path, '--encoding', 'windows-1252')
        self.assertEqual(valid.returncode, 0, valid.stderr)
        self.assertEqual(json.loads(valid.stdout)['encoding'], 'cp1252')
        for options in ((), ('--encoding', 'nosuch'), ('--encoding', 'unicode_escape'),
                        ('--encoding', 'base64'), ('--max-tokens', '0')):
            proc = self.cli(path, *options)
            self.assertEqual(proc.returncode, 2, proc.stderr)
            self.assertEqual(proc.stdout, '')
            self.assertIn('Chunks stopped:', proc.stderr)
            self.assertNotIn('Traceback', proc.stderr)
        self.assertEqual(self.cli(self.scratch / 'missing').returncode, 2)

    def test_product_cli_without_site_packages_or_legacy_modules(self):
        path = self.source(b'1. TITLE\nLocal text only.')
        code = """import runpy, sys
sys.modules.update({name: None for name in (
    'pymupdf', 'numpy', 'insurance_rag.answers', 'insurance_rag.comparison',
    'insurance_rag.ingest', 'insurance_rag.indexing', 'insurance_rag.retrieval',
    'insurance_rag.safety_gate', 'insurance_rag.page_inspection')})
sys.argv = ['insurance_rag', 'chunks', '--source', sys.argv[1]]
runpy.run_module('insurance_rag', run_name='__main__')
"""
        proc = subprocess.run([sys.executable, '-B', '-S', '-c', code, str(path)],
                              cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(json.loads(proc.stdout)['chunks'][0]['text'], path.read_text())

    def test_output_and_invariant_failures_are_not_success(self):
        from insurance_rag.__main__ import main
        path = self.source(b'Text.')
        argv = ['insurance_rag', 'chunks', '--source', str(path)]
        for target in ('insurance_rag.chunking.verify_coverage',
                       'insurance_rag.__main__.json.dumps'):
            output, error = io.StringIO(), io.StringIO()
            with patch.object(sys, 'argv', argv), patch(target, side_effect=ChunkingError('failure')), \
                 contextlib.redirect_stdout(output), contextlib.redirect_stderr(error):
                self.assertEqual(main(), 2)
            self.assertEqual(output.getvalue(), '')
            self.assertIn('Chunks stopped:', error.getvalue())
        error = io.StringIO()
        with patch.object(sys, 'argv', argv), patch('sys.stdout.write', side_effect=OSError('write failed')), \
             contextlib.redirect_stderr(error):
            self.assertEqual(main(), 2)
        self.assertIn('write failed', error.getvalue())

    def test_explicit_bom_encodings_and_legacy_argument_metadata(self):
        for encoding in ('utf-8-sig', 'utf-16', 'utf-16-le', 'utf-32', 'latin-1'):
            raw = 'Café\r\n'.encode(encoding)
            proc = self.cli(self.source(raw), '--encoding', encoding)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(''.join(c['text'] for c in json.loads(proc.stdout)['chunks']), 'Café\r\n')
        from insurance_rag.__main__ import ANSWER_FIELDS, DEFAULT_PROFILE
        from insurance_rag.answers import FIELDS
        from insurance_rag.comparison import DEFAULT_PROFILE as profile
        self.assertEqual(ANSWER_FIELDS, tuple(FIELDS))
        self.assertEqual(DEFAULT_PROFILE, profile)

    def test_closed_stdout_pipe_returns_exit_two_without_shutdown_failure(self):
        path = self.source(b'1. TITLE\nAll source text stays intact.')
        with subprocess.Popen([sys.executable, '-B', '-m', 'insurance_rag', 'chunks',
                               '--source', str(path)], cwd=ROOT,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
            proc.stdout.close()
            error = proc.stderr.read().decode()
            self.assertEqual(proc.wait(), 2, error)
        self.assertIn('Chunks stopped:', error)
        self.assertNotIn('Exception ignored', error)

    def test_file_size_limit_stdout_failure_returns_exit_two(self):
        path = self.source(b'1. TITLE\nSmall report triggers a buffered flush.')
        code = """import resource, runpy, signal, sys
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
sys.argv = ['insurance_rag', 'chunks', '--source', sys.argv[1]]
runpy.run_module('insurance_rag', run_name='__main__')
"""
        with (self.scratch / 'limited-stdout.json').open('wb') as sink:
            proc = subprocess.run([sys.executable, '-B', '-c', code, str(path)],
                                  cwd=ROOT, stdout=sink, stderr=subprocess.PIPE)
        error = proc.stderr.decode()
        self.assertEqual(proc.returncode, 2, error)
        self.assertIn('Chunks stopped:', error)
        self.assertNotIn('Exception ignored', error)
        self.assertNotIn('Traceback', error)

    def test_stdout_descriptor_closed_at_startup_returns_exit_two(self):
        path = self.source(b'Text.')
        code = """import os, sys
os.close(1)
os.execv(sys.executable, [sys.executable, '-B', '-m', 'insurance_rag',
                         'chunks', '--source', sys.argv[1]])
"""
        proc = subprocess.run([sys.executable, '-B', '-c', code, str(path)],
                              cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        error = proc.stderr.decode()
        self.assertEqual(proc.returncode, 2, error)
        self.assertEqual(proc.stdout, b'')
        self.assertIn('Chunks stopped:', error)
        self.assertNotIn('Traceback', error)

    def test_text_chunker_stays_outside_inspection_producer_graph(self):
        import ast

        package = ROOT / 'insurance_rag'
        tree = ast.parse((package / 'inspection_artifacts.py').read_text())
        roots = next(ast.literal_eval(n.value) for n in tree.body
                     if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'PRODUCERS' for t in n.targets))
        pending, seen = list(roots), set()
        while pending:
            name = pending.pop()
            if name in seen:
                continue
            seen.add(name)
            module = ast.parse((package / (name.replace('.', '/') + '.py')).read_text())
            pending.extend(n.module for n in ast.walk(module)
                           if isinstance(n, ast.ImportFrom) and n.level == 1 and n.module)
        self.assertNotIn('chunking', seen)
        self.assertNotIn('__main__', seen)
        for name in ('safety_gate', 'metadata', 'source_tagging'):
            module = ast.parse((package / f'{name}.py').read_text())
            self.assertFalse(any(isinstance(n, ast.ImportFrom) and n.module == 'chunking'
                                 for n in ast.walk(module)), name)

    def test_section_labels_follow_heading_on_every_continuation(self):
        text = 'Intro.\n\n1. FIRST\nA b c. D e f.\n\n2. SECOND\nZ.'
        chunks = chunk_text(text, 3)
        first, second = text.index('1. FIRST'), text.index('2. SECOND')
        for c in chunks:
            expected = None if c.start < first else '1. FIRST' if c.start < second else '2. SECOND'
            self.assertEqual(c.section, expected)
        self.assertGreater(sum(c.section == '1. FIRST' for c in chunks), 1)
        self.assertEqual(''.join(text[c.start:c.end] for c in chunks), text)

    def test_section_labels_trim_only_heading_decoration_whitespace(self):
        text = '\ufeff  # TITLE  \r\nA b c d. E f g.\r\n'
        chunks = chunk_text(text, 1)
        self.assertTrue(chunks[0].oversized_heading)
        self.assertTrue(all(c.section == '# TITLE' for c in chunks))
        for body in ('No recognized headings. More words.', ' \t\r\n'):
            self.assertTrue(all(c.section is None for c in chunk_text(body, 1)))
        self.assertEqual(chunk_text(''), [])

    def test_cli_section_labels_keep_document_identity_at_top_level(self):
        path = self.source(b'Intro.\n\n1. TITLE\nOne.\n')
        proc = self.cli(path)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        report = json.loads(proc.stdout)
        self.assertEqual([c['section'] for c in report['chunks']], [None, '1. TITLE'])
        self.assertEqual(report['source'], str(path))
        self.assertIn('source_sha256', report)
        for c in report['chunks']:
            self.assertNotIn('source', c)
            self.assertNotIn('source_sha256', c)


if __name__ == '__main__':
    unittest.main()
