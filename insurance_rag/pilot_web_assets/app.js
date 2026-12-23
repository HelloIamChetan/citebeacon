const form = document.querySelector('#ask-form');
const question = document.querySelector('#question');
const documents = document.querySelector('#documents');
const count = document.querySelector('#source-count');
const ask = document.querySelector('#ask');
const answer = document.querySelector('#answer-content');
const status = document.querySelector('#run-status');
const citations = document.querySelector('#citations');
const citationList = document.querySelector('#citation-list');
const download = document.querySelector('#download');
const examples = document.querySelectorAll('.example');
let transcriptWarning = '';
let busy = false;
let sealedRecord = '';

function selectedDocuments() {
  return [...documents.querySelectorAll('input:checked')].map(input => input.value);
}

function syncControls() {
  const selected = selectedDocuments().length;
  count.textContent = documents.querySelector('input') ? `${selected} selected` : '';
  ask.disabled = busy || selected === 0 || !question.value.trim();
  question.disabled = busy;
  for (const input of documents.querySelectorAll('input')) input.disabled = busy;
  for (const button of examples) button.disabled = busy;
}

function showStatus(message, tone = '') {
  status.textContent = message;
  status.className = tone || 'muted';
  status.hidden = !message;
}

function node(tag, text, className) {
  const element = document.createElement(tag);
  element.textContent = text;
  if (className) element.className = className;
  return element;
}

async function loadDocuments() {
  try {
    const response = await fetch('/api/documents');
    const result = await response.json();
    if (!response.ok) throw new Error(result.error);
    if (result.transcript_warning) {
      transcriptWarning = result.transcript_warning;
      document.querySelector('.pilot').textContent = 'Public policy pilot';
      document.querySelector('h1').textContent = 'Ask about Amberfinch Meadow (fictional)';
      document.querySelector('.introduction p').textContent =
        'This unverified transcript covers 49 pages. OpenAI receives the full text and your question. Use fictional examples and leave out personal details.';
      question.placeholder = 'What happens if I choose a room above my entitlement?';
      examples[0].textContent = 'Room upgrade';
      examples[0].dataset.question = question.placeholder;
    }
    documents.replaceChildren();
    for (const documentInfo of result.documents) {
      const label = node('label', '', 'document');
      const checkbox = document.createElement('input');
      checkbox.type = 'checkbox';
      checkbox.value = documentInfo.id;
      checkbox.checked = true;
      label.append(checkbox, node('span', documentInfo.name));
      documents.append(label);
    }
  } catch {
    documents.replaceChildren(node('p', 'Restart the local pilot and reload this page.', 'status-error'));
  }
  syncControls();
}

function renderResult(result) {
  showStatus(result.status === 'partial_answer' ? 'Some parts could be answered.' : '');

  if (transcriptWarning && result.parts.length) {
    answer.append(node('p', transcriptWarning, 'verify-note'));
  }
  const namesById = new Map([...documents.querySelectorAll('input:checked')].map(input => [
    input.value, input.nextElementSibling.textContent,
  ]));
  function sourceNames(attachments) {
    const names = [...namesById.values()];
    return attachments.map(({document_id, display_name}) => (
      names.filter(name => name === display_name).length > 1
        ? `${display_name} (document ${document_id})` : display_name
    )).join(', ');
  }

  const excerpts = new Map();
  for (const citation of result.citations) {
    const details = document.createElement('details');
    details.id = `citation-${citation.id}`;
    const names = sourceNames(citation.attachments);
    details.append(node('summary', `${citation.id} · ${names}`),
      node('p', `${citation.section} · ${transcriptWarning ? 'transcript ' : ''}characters ${citation.start}–${citation.end - 1}`),
      node('blockquote', citation.text));
    citationList.append(details);
    excerpts.set(citation.id, details);
  }
  citations.hidden = excerpts.size === 0;

  for (const part of result.parts) {
    const section = node('section', '', 'answer-part');
    section.append(node('h3', part.question));
    const tone = ['conflict', 'applicability_unclear'].includes(part.outcome) ? 'status-conflict' : 'muted';
    section.append(node('p', part.label, tone));
    for (const entry of part.entries) {
      const row = node('div', '', 'claim');
      if (entry.text) {
        const prefix = entry.scope && !entry.calculation ? `Under ${entry.scope}: ` : '';
        row.append(node('p', prefix + entry.text));
      } else {
        const roles = {source_term: 'Stated term', applicability: 'Applicability condition'};
        if (roles[entry.role]) row.append(node('p', roles[entry.role]));
      }
      const cited = sourceNames(entry.cited_attachments);
      row.append(node('p', `Cited: ${cited}`, 'source-attribution'));
      if (entry.other_attachments.length) {
        const other = sourceNames(entry.other_attachments);
        row.append(node('p', `Not cited here: ${other}`, 'source-attribution'));
      }
      for (const id of entry.citation_ids) {
        const link = node('a', id, 'citation-link');
        link.href = `#citation-${id}`;
        link.setAttribute('aria-label', `Read citation ${id}`);
        link.addEventListener('click', () => {
          const excerpt = excerpts.get(id);
          excerpt.open = true;
          excerpt.querySelector('summary').focus({preventScroll: true});
        });
        row.append(link);
      }
      section.append(row);
    }
    answer.append(section);
  }
  if (result.parts.some(part => part.entries.some(entry => entry.text))) {
    answer.append(node('p', 'AI generated this answer. Local checks do not verify the accuracy of its claims.', 'verify-note'));
  }
  if (!result.parts.length) {
    answer.append(node('p', result.text, result.status === 'error' ? 'outcome status-error' : 'outcome'));
  }

  sealedRecord = result.sealed_record;
  download.hidden = !sealedRecord;
}

form.addEventListener('submit', async event => {
  event.preventDefault();
  const text = question.value.trim();
  const selected = selectedDocuments();
  if (busy || !text || !selected.length) return;

  busy = true;
  syncControls();
  answer.replaceChildren();
  citationList.replaceChildren();
  citations.hidden = true;
  download.hidden = true;
  sealedRecord = '';
  showStatus('Searching the selected documents and checking the answer…');

  try {
    const response = await fetch('/api/ask', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({question: text, documents: selected}),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'The question could not be processed.');
    renderResult(result);
  } catch (error) {
    showStatus(error.message === 'Load failed' || error.message === 'Failed to fetch'
      ? 'Could not reach the local pilot. Check that it is running and try again.' : error.message, 'status-error');
  } finally {
    busy = false;
    syncControls();
  }
});

documents.addEventListener('change', syncControls);
question.addEventListener('input', syncControls);
for (const button of examples) {
  button.addEventListener('click', () => {
    question.value = button.dataset.question;
    syncControls();
    question.focus();
  });
}
download.addEventListener('click', () => {
  const url = URL.createObjectURL(new Blob([sealedRecord + '\n'], {type: 'application/json'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = 'insurance-rag-answer.json';
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});

loadDocuments();
