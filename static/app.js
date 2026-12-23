const $ = id => document.getElementById(id);
let topicId = null;
let offline = '';  // a note in the header when no real model is in use

// Model output is untrusted, so text always goes in through textContent, never innerHTML.
function el(tag, className, text) {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}
function addMessage(who, text) {
  const node = el('div', 'msg ' + who, text);
  $('log').append(node);
  scrollDown();
  return node;
}
function scrollDown() {
  $('log').scrollTop = $('log').scrollHeight;
}
// When the answer is there, start reading at its question, not at the end of the answer.
function scrollToQuestion() {
  const questions = $('log').querySelectorAll('.you');
  $('log').scrollTop = questions[questions.length - 1].offsetTop - $('log').offsetTop - 32;
}

// The blank page on the right shows one diagram large. The strip keeps the earlier ones.
function showPlate(image) {
  $('plateImg').src = image.url;
  $('plateImg').alt = image.title;
  $('plateLabel').textContent = image.supplied ? '' : image.label;
  $('plateTitle').textContent = image.title;
  $('plateEmpty').hidden = true;
  $('plate').hidden = false;
  $('plate').classList.remove('new');
  void $('plate').offsetWidth;  // restart the small entrance animation
  $('plate').classList.add('new');
  let current = [...$('strip').children].find(b => b.dataset.url === image.url);
  if (!current) {
    current = el('button', '', '');
    current.type = 'button';
    current.dataset.url = image.url;
    current.setAttribute('aria-label', 'Show ' + image.title);
    current.append(picture(image));
    current.onclick = () => showPlate(image);
    $('strip').append(current);
  }
  for (const b of $('strip').children) b.setAttribute('aria-pressed', b === current);
}
function clearPlate(text) {
  $('plate').hidden = true;
  $('plateEmpty').textContent = text;
  $('plateEmpty').hidden = false;
  for (const b of $('strip').children) b.setAttribute('aria-pressed', false);
}
function picture(image) {
  const img = document.createElement('img');
  img.src = image.url;
  img.alt = image.title;
  return img;
}
function clearBook() {
  $('log').replaceChildren();
  $('strip').replaceChildren();
  clearPlate('Diagrams for your answers are drawn on this page.');
}
function setStatus(text, isError = false) {
  $('status').textContent = text;
  $('status').className = isError ? 'error' : '';
}
function showProgress(stage, percent) {
  setStatus(`${stage}... ${percent}%`);
  $('progress').hidden = false;
  $('progress').value = percent;
}
function setChat(enabled) {
  $('question').disabled = $('sendBtn').disabled = !enabled;
  for (const b of $('topics').children) b.disabled = !enabled;
}

function ready(topic, name) {
  topicId = topic.topicId;
  $('book').dataset.state = 'open';
  $('fileName').textContent = 'Choose a PDF';
  setStatus(`${name}: ${topic.pages} pages, ${topic.chunks} chunks, ${topic.images} diagrams${offline}`);
  $('topics').replaceChildren(...(topic.topics || []).map(name => {
    const button = el('button', '', name);
    button.type = 'button';
    button.onclick = () => { $('question').value = 'Explain ' + name; $('chatForm').requestSubmit(); };
    return button;
  }));
}

// Calls the API and turns every kind of failure into one readable message.
async function api(url, options) {
  let response;
  try { response = await fetch(url, options); }
  catch { throw new Error('Cannot reach the server. Is it running?'); }
  const data = await response.json().catch(() => ({}));
  if (response.ok) return data;
  const detail = Array.isArray(data.detail) ? data.detail[0].msg : data.detail;
  throw new Error(detail || 'Server error ' + response.status);
}

$('file').onchange = () => { $('fileName').textContent = $('file').files[0]?.name || 'Choose a PDF'; };

// A PDF can also be dropped anywhere on the page.
document.ondragover = event => { event.preventDefault(); $('book').classList.add('dragging'); };
document.ondragleave = () => $('book').classList.remove('dragging');
document.ondrop = event => {
  event.preventDefault();
  $('book').classList.remove('dragging');
  if (!event.dataTransfer.files.length || $('uploadBtn').disabled) return;
  $('file').files = event.dataTransfer.files;
  $('file').onchange();
  $('uploadForm').requestSubmit();
};

$('uploadForm').onsubmit = async event => {
  event.preventDefault();
  const file = $('file').files[0];
  if (!file) return setStatus('Choose a PDF first.', true);
  $('uploadBtn').disabled = true;
  setChat(false);
  showProgress('Uploading', 0);
  const body = new FormData();
  body.append('file', file);
  try {
    let topic = await api('/upload?wait=false', { method: 'POST', body });
    while (topic.status === 'processing') {
      await new Promise(done => setTimeout(done, 700));
      topic = await api('/status/' + topic.topicId);
      if (topic.status === 'processing') showProgress(topic.stage, topic.percent);
    }
    if (topic.status === 'failed') throw new Error(topic.detail);
    clearBook();
    ready(topic, file.name);
    try { localStorage.setItem('topic', JSON.stringify({ id: topicId, name: file.name })); } catch {}
  } catch (error) {
    setStatus(error.message, true);
  }
  $('progress').hidden = true;
  $('uploadBtn').disabled = false;
  setChat(topicId !== null);
};

$('chatForm').onsubmit = async event => {
  event.preventDefault();
  const question = $('question').value.trim();
  if (!question) return;
  $('question').value = '';
  setChat(false);
  addMessage('you', question);
  const bubble = addMessage('tutor', 'Reading the chapter');
  bubble.classList.add('thinking');
  try {
    const reply = await api('/chat', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ topicId, question })
    });
    bubble.textContent = reply.answer;
    if (reply.image) {
      const card = el('button', 'fig', '');
      const caption = el('span', '', '');
      if (!reply.image.supplied) caption.append(el('b', '', reply.image.label), ' ');
      caption.append(reply.image.title);
      card.type = 'button';
      card.append(picture(reply.image), caption);
      card.onclick = () => showPlate(reply.image);
      bubble.append(card);
      showPlate(reply.image);
    } else {
      clearPlate('No diagram for this answer.');
    }
    const pages = [...new Set(reply.sources.flatMap(s => s.pages))].sort((a, b) => a - b);
    if (pages.length) bubble.append(el('span', 'pages', (pages.length > 1 ? 'From pages ' : 'From page ') + pages.join(', ')));
  } catch (error) {
    bubble.textContent = error.message;
    bubble.classList.add('error');
  }
  bubble.classList.remove('thinking');
  scrollToQuestion();
  setChat(true);
  $('question').focus();
};

// After a page refresh or a server restart, continue with the last chapter if it is still saved.
(async () => {
  try {
    if ((await api('/health')).offline) offline = '. Offline mode, no AI model.';
    const last = JSON.parse(localStorage.getItem('topic'));
    const topic = await api('/status/' + last.id);
    if (topic.status !== 'ready' || topicId || $('uploadBtn').disabled) return;
    ready(topic, last.name);
    setChat(true);
  } catch {}
})();
