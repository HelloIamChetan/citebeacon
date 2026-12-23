"""The only unverified public transcript approved for the local attachment pilot."""
from pathlib import Path

from . import learning_embeddings as le
from .chunking import Chunk

EDITION = 'Amberfinch Meadow (fictional) · DEMO-MEADOW-001'
PURPOSE = 'public-transcript-pilot-1'
CHUNKER = 'transcript-page-lines-1'
NOTICE = 'Unverified transcript. Check the original PDF before relying on this answer.'
BASE = le.ROOT / 'outputs/vector-db/unavailable-in-public-snapshot'
PDF = BASE / 'wording.pdf'
PACKET = BASE / 'inputs.json'
SOURCE = BASE / 'meadow-pilot.txt'
PDF_SHA = 'unavailable-in-public-snapshot'
PACKET_SHA = 'unavailable-in-public-snapshot'
TEXT_SHA = 'unavailable-in-public-snapshot'
LAYOUT_SHA = 'unavailable-in-public-snapshot'
RECIPE = le.ROOT / 'config/learning-embeddings/bge-small.v3.recipe.json'
PROVENANCE = dict(mode=PURPOSE, edition=EDITION, pdf_sha256=PDF_SHA, packet_sha256=PACKET_SHA,
                  transcript_sha256=TEXT_SHA, layout_sha256=LAYOUT_SHA, catalogue='unreviewed',
                  warning=NOTICE)


def _read(path, digest):
    if path.resolve() != path or le.sha(raw := path.read_bytes()) != digest:
        raise ValueError('Public pilot source changed. Restore the original pinned files.')
    return raw


def pages():
    _read(PDF, PDF_SHA)
    sections = le.decode_json(_read(PACKET, PACKET_SHA))['pages']
    if len(sections) != 49 or not all(page.strip() for page in sections):
        raise ValueError('Expected all 49 transcript pages.')
    return [page + ('\n' if i < 49 else '') for i, page in enumerate(sections, 1)]


def source(path):
    if (le.ROOT / path).absolute() != SOURCE:
        raise ValueError('Select the pinned public pilot transcript path.')
    text = ''.join(pages())
    raw = _read(SOURCE, TEXT_SHA)
    if raw != text.encode():
        raise ValueError('The public transcript does not match its page packet.')
    return SOURCE, raw, text


def select(documents):
    public = [d for d in documents if d['source_sha256'] == TEXT_SHA]
    if not public:
        return False
    if len(documents) != 1 or public[0]['display_name'] != EDITION:
        raise ValueError('Use the public transcript alone with its fixed edition name.')
    source(public[0]['file_path'])
    return True


def label(page, part, count):
    return f'Unverified transcript · page {page}, part {part} of {count}'


def partition(model):
    spans = []
    start = 0
    for number, page in enumerate(pages(), 1):
        blocks = []
        block = ''
        for line in page.splitlines(keepends=True):
            if block and len(model.tokenizer.encode(block + line).ids) > 512:
                blocks.append(block)
                block = ''
            block += line
        blocks.append(block)
        for part, block in enumerate(blocks, 1):
            end = start + len(block)
            spans.append(Chunk(start, end, section=label(number, part, len(blocks))))
            start = end
    return spans


def verify_passages(hits):
    """Reconstruct page labels from pinned text and lengths, never from search metadata."""
    blocks = list(hits)
    layout = []
    cursor = index = 0
    for number, page in enumerate(pages(), 1):
        base = cursor
        end = base + len(page)
        first = index
        while cursor < end and index < len(blocks):
            h = blocks[index]
            if (h['start'] != cursor or not cursor < h['end'] <= end or h['ordinal'] != index
                    or h['text'] != page[cursor-base:h['end']-base]):
                raise ValueError('Invalid public passage range or text.')
            layout.append([number, h['end'] - cursor])
            cursor = h['end']
            index += 1
        if cursor != end or any(blocks[j]['section'] != label(number, j-first+1, index-first)
                                for j in range(first, index)):
            raise ValueError('Incomplete or incorrectly labelled public page.')
    if index != len(blocks) or le.sha(le.canonical(layout)) != LAYOUT_SHA:
        raise ValueError('Expected the complete pinned transcript partition.')


def prepare(config, folder):
    from . import vector_builds, vector_store

    cfg = vector_store.config(config)
    destination = vector_store.path(folder, exists=False)
    raw = ''.join(pages()).encode()
    if le.sha(raw) != TEXT_SHA:
        raise ValueError('Transcript hash mismatch.')
    if not SOURCE.exists():
        with SOURCE.open('xb') as stream:
            stream.write(raw)
    source(SOURCE)
    destination.mkdir()
    qualification = destination / 'qualification.json'
    artifact = destination / 'embeddings.json'
    le.qualify(RECIPE, qualification)
    le.embed(SOURCE, RECIPE, qualification, artifact, public_transcript=True)
    return vector_builds.import_build(cfg, [artifact], [qualification])
