"""Run the attachment-answer pilot against the configured local Qdrant build."""

import os
import sys

from . import learning_embeddings as le, public_policy
from .attached_answers import Attachment, ask_attached_documents
from .luna_answers import LunaAdapter
from .query_embedding import _silence_failed_stream


_PROMPTS = le.ROOT / 'config/learning-embeddings/luna-pilot-prompts.v33.fictional.json'


def pilot_attachments(pairs) -> list[Attachment]:
    attachments = []
    unavailable = []
    for index, (source, target) in enumerate(pairs, start=1):
        try:
            public = le.ROOT / source == public_policy.SOURCE
            read = public_policy.source if public else le.fixture_source
            file_path, raw, _ = read(source)
        except (OSError, ValueError):
            unavailable.append(f'{source.name} (document {index})')
            continue
        attachments.append({
            'document_id': str(index), 'display_name': public_policy.EDITION if public else source.name, 'file_path': file_path,
            'source_sha256': le.sha(raw), 'target_path': target,
        })
    if unavailable:
        raise le.LearningError('Restore the pinned public transcript or select approved fictional fixtures for ' + ', '.join(unavailable) + '.')
    public_policy.select(attachments)
    return attachments


def pilot_adapter(attachments=()) -> LunaAdapter:
    if not os.environ.get('OPENAI_API_KEY'):
        raise le.LearningError('Configure OPENAI_API_KEY in the local environment before asking.')
    prompts = le.read_json(_PROMPTS)
    le.keys(prompts, {'propose_instructions'}, 'Luna pilot instructions')
    return LunaAdapter(**prompts, public_transcript=public_policy.select(attachments))


def run(args):
    """Print the cited result and optionally save its sealed evidence record."""
    try:
        if sys.stdout is None or sys.stdout.closed:
            raise le.LearningError('Reopen or redirect stdout before asking.')
        if not args.question.strip():
            raise le.LearningError('Supply a question about the fictional attachments.')
        if args.output is not None:
            parent = args.output.parent.resolve()
            if (not parent.is_dir() or not parent.is_relative_to(le.ROOT)
                    or args.output.exists() or args.output.is_symlink()):
                raise le.LearningError('Use a new output path in an existing project directory.')
        attachments = pilot_attachments(args.attachment)
        adapter = pilot_adapter(attachments)
        result = ask_attached_documents(args.config, args.question,
                                        attachments=attachments, adapter=adapter)
        if args.output is not None:
            le.save_new(args.output, result)
        try:
            sys.stdout.write(result['text'].rstrip('\n') + '\n')
            sys.stdout.flush()
        except (OSError, ValueError):
            _silence_failed_stream(sys.stdout)
            raise le.LearningError('Stdout failed. Preserve any saved record and redirect stdout.') from None
    except (OSError, ValueError) as exc:
        print(f'Ask attached stopped: {exc}', file=sys.stderr)
        return 2
    if result['status'] == 'error' or result.get('reason') == 'attachment_unavailable':
        return 2
    return {'answer': 0, 'disagreement': 0, 'partial_answer': 3}.get(result['status'], 1)
