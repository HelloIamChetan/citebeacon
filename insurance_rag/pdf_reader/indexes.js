"use strict";
const byId = id => document.getElementById(id);
const meta = name => document.querySelector('meta[name="' + name + '"]').content;
const selection = byId("selection");
const upload = byId("upload");
const file = byId("file");
const statusLine = byId("status");
const feedback = byId("feedback");
const results = byId("results");
let searching = false;
let prefs, library = [], pendingAsk, refreshing = false, refreshLater = false;
const ask = byId("ask");
const sharing = byId("sharing");
const label = item => item.name + " · " + item.source.slice(0,8);
const selectedItems = () => library.filter(item => !selection.value || item.id === selection.value);

function updateControls() {
  const busy = refreshing || searching;
  const ready = !!library.length && !busy;
  byId("search").disabled = selection.disabled = !ready;
  byId("refresh").disabled = busy;
  byId("settings").disabled = !prefs || busy;
  const files = selectedItems().filter(item => prefs && !prefs.private.includes(item.source));
  ask.disabled = !ready || !files.length;
  byId("mode").textContent = !prefs ? "Hosted settings unavailable" :
    prefs.enabled ? "Ask shares excerpts with OpenAI. Search stays local." : "Ask requires OpenAI sharing, currently off. Search stays local.";
  byId("eligible").textContent = files.length ? "Eligible for Ask · " + files.map(label).join(", ") :
    library.length ? "Use local search for local-only PDFs." : "";
}

async function post(path, data = {}) {
  const pdf = data instanceof File;
  const headers = {"X-Reader": meta("session"), "X-CSRF": meta("csrf"),
                   "Content-Type": pdf ? "application/pdf" : "application/json"};
  if (pdf) {
    headers["X-Filename"] = encodeURIComponent(data.name);
    headers["X-Local-Only"] = String(byId("private").checked);
    headers["X-Settings"] = prefs?.revision || "";
  }
  let value;
  try {
    const response = await fetch(path, {method:"POST", headers, body:pdf ? data : JSON.stringify(data)});
    value = await response.json();
  } catch {
    throw new Error("Lost connection. Check the reader and reload this page.");
  }
  if (value.error) throw new Error(value.error);
  return value;
}

function add(parent, tag, text) {
  const element = document.createElement(tag);
  element.textContent = text;
  parent.append(element);
  return element;
}

function clearSearch() {
  results.replaceChildren();
  feedback.textContent = "";
}

async function refresh() {
  if (searching || refreshing || sharing.open) { refreshLater = true; return; }
  refreshing = true;
  refreshLater = false;
  updateControls();
  statusLine.textContent = "Checking saved indexes…";
  byId("refresh").disabled = selection.disabled = byId("search").disabled = true;
  try {
    const {items, unavailable} = await post("/indexes");
    library = items;
    prefs = await post("/settings").catch(() => null);
    const previous = selection.value;
    selection.replaceChildren(new Option("All indexed PDFs", ""));
    byId("list").replaceChildren();
    for (const item of items) {
      selection.add(new Option(label(item), item.id));
      const row = add(byId("list"), "article", "");
      add(row, "h3", items.some(other => other !== item && other.name === item.name) ? label(item) : item.name);
      add(row, "p", item.pages + " of " + item.total + " pages indexed").className = "coverage";
      const details = add(row, "details", "");
      add(details, "summary", "Coverage details");
      const coverage = ["File ID " + item.source.slice(0,8),
                        item.records + " searchable passages and records",
                        item.previews + " chart previews"];
      if (item.chartGaps) coverage.push(item.chartGaps + " missing previews");
      add(details, "p", coverage.join(" · ")).className = "coverage";
      if (prefs) {
        const mark = add(row, "label", "");
        const box = add(mark, "input", "");
        box.type = "checkbox";
        box.setAttribute("aria-label", "Local only for " + label(item));
        box.checked = prefs.private.includes(item.source);
        mark.append("Local only");
        box.onchange = async () => {
          box.disabled = true;
          try {
            prefs = await post("/configure", {id:item.id, private:box.checked, revision:prefs.revision});
            updateControls();
          } catch (error) {
            box.checked = !box.checked;
            statusLine.textContent = error.message;
          } finally { box.disabled = false; }
        };
      }
      for (const [reason, count] of Object.entries(item.gaps)) {
        add(details, "p", count + " · " + (reason === "partial" ? "Partially indexed" : reason));
      }
    }
    if (items.some(item => item.id === previous)) selection.value = previous;
    if (selection.value !== previous) clearSearch();
    selection.disabled = !items.length;
    statusLine.textContent = items.length ? "" : "No searchable PDFs yet. Use Upload and index PDF to add one.";
    if (unavailable) statusLine.textContent += " " + unavailable + " saved builds unavailable. Check the source and model files, then refresh.";
  } catch (error) {
    statusLine.textContent = error.message;
  } finally {
    refreshing = false;
    updateControls();
    if (refreshLater) refresh();
  }
}

async function monitor(job, started = false) {
  try {
    job = job || await post("/status");
    byId("import").textContent = job.stage ? job.name + " · " + job.stage : "";
    upload.disabled = job.busy;
    if (job.busy) {
      setTimeout(() => monitor(null, true), 1200);
    } else if (job.message) {
      byId("uploadError").textContent = job.message;
    } else if (started) {
      await refresh();
    }
  } catch (error) {
    byId("uploadError").textContent = error.message;
    upload.disabled = false;
  }
}

upload.onclick = () => {
  byId("private").checked = !prefs;
  byId("importDialog").showModal();
};
byId("cancelUpload").onclick = () => byId("importDialog").close();
byId("choose").onclick = () => {
  byId("importDialog").close();
  file.click();
};
file.onchange = async () => {
  const pdf = file.files[0];
  if (!pdf) return;
  file.value = "";
  upload.disabled = true;
  byId("uploadError").textContent = "";
  byId("import").textContent = "Uploading " + pdf.name;
  try {
    if (!pdf.size || pdf.size > 50000000) throw new Error("Choose a non-empty PDF up to 50 MB.");
    const job = await post("/upload", pdf);
    if (byId("private").checked) await refresh();
    await monitor(job, true);
  } catch (error) {
    byId("import").textContent = "";
    byId("uploadError").textContent = error.message;
    upload.disabled = false;
  }
};

function settings(request) {
  pendingAsk = request;
  byId("cap").value = prefs.cap;
  byId("filesToShare").textContent = byId("eligible").textContent;
  byId("off").hidden = !prefs.enabled;
  byId("save").textContent = request ? "Enable and ask" : prefs.enabled ? "Save" : "Enable answers";
  byId("settingError").textContent = "";
  byId("usage").textContent = "Index library only, separate from collection chat. Used or reserved this month $"
    + (prefs.spent / 1e9).toFixed(6) + " (" + prefs.pending + " unsettled). Up to $0.00538 per question. Resets on the first of each month.";
  sharing.showModal();
}
byId("settings").onclick = () => settings(null);
byId("cancel").onclick = () => sharing.close();
sharing.onclose = () => { if (refreshLater && !searching) refresh(); };

async function configure(enabled) {
  if (enabled && !byId("cap").reportValidity()) return;
  const request = enabled && pendingAsk;
  byId("off").disabled = byId("save").disabled = true;
  try {
    prefs = await post("/configure", {enabled, revision:prefs.revision,
      cap:enabled ? byId("cap").valueAsNumber : prefs.cap});
    const proceed = sharing.open && request;
    sharing.close();
    updateControls();
    if (proceed) await run(request, true);
  } catch (error) {
    byId("settingError").textContent = error.message;
  } finally { byId("off").disabled = byId("save").disabled = false; }
}
byId("off").onclick = () => configure(false);
byId("save").onclick = () => configure(true);

let pageRequest = 0;
byId("closePage").onclick = () => byId("preview").close();
async function showPage(ref) {
  const ticket = ++pageRequest;
  const canvas = byId("image");
  canvas.hidden = true;
  byId("pageTitle").textContent = ref.name + " · Page " + ref.page;
  byId("passage").textContent = ref.excerpt;
  byId("pageStatus").textContent = "Checking original page…";
  byId("preview").showModal();
  byId("preview").scrollTop = 0;
  try {
    const data = await post("/page", {id:ref.id, page:ref.page});
    if (ticket !== pageRequest) return;
    canvas.width = data.width;
    canvas.height = data.height;
    const ctx = canvas.getContext("2d");
    const pixels = ctx.createImageData(data.width, data.height);
    const rgb = atob(data.rgb);
    for (let i=0,j=0; i<rgb.length;) {
      for (let k=0;k<3;k++) pixels.data[j++] = rgb.charCodeAt(i++);
      pixels.data[j++] = 255;
    }
    ctx.putImageData(pixels, 0, 0);
    canvas.hidden = false;
    byId("pageStatus").textContent = "";
  } catch (error) {
    if (ticket === pageRequest) byId("pageStatus").textContent = error.message;
  }
}

function showAnswer(data, question) {
  feedback.textContent = data.claims.length ? "Check the cited pages. Extracted text and generated answers can contain errors."
    : "I couldn't find enough evidence to answer. Try a narrower question or search locally.";
  if (data.ranking && data.claims.length) {
    feedback.textContent = "This comparison covers only the passages retrieved. It cannot establish a category-wide winner.";
  }
  add(results, "h2", "Answer");
  const original = add(results, "p", question);
  original.className = "original";
  original.hidden = byId("query").value.trim() === question;
  if (data.claims.length) {
    const summary = add(results, "p", "");
    summary.className = "summary";
    const sources = add(results, "article", "");
    add(sources, "h3", "Supporting citations");
    const references = new Map();
    for (const claim of data.claims) {
      if (summary.childNodes.length) summary.append(" ");
      summary.append(claim.text.trim());
      const numbers = new Set();
      for (const ref of claim.citations) {
        const key = JSON.stringify([ref.id, ref.page, ref.excerpt, ref.review, ref.inferred]);
        if (!references.has(key)) {
          const number = references.size + 1;
          const title = ref.name + " · Page " + ref.page + (ref.review ? " · Check transcription" : "")
            + (ref.inferred ? " · Inferred name" : "");
          const button = add(sources, "button", "");
          button.setAttribute("aria-label", "Open citation " + number + ", " + title);
          add(button, "span", "[" + number + "]").className = "number";
          const body = add(button, "span", "");
          add(body, "strong", title);
          add(body, "span", ref.excerpt).className = "excerpt";
          add(button, "span", "Open page").className = "open";
          button.className = "citation";
          button.onclick = () => showPage(ref);
          references.set(key, {number, button});
        }
        const {number, button} = references.get(key);
        if (numbers.has(number)) continue;
        numbers.add(number);
        const marker = add(summary, "button", "[" + number + "]");
        marker.className = "reference";
        marker.setAttribute("aria-label", button.getAttribute("aria-label"));
        marker.onclick = button.onclick;
      }
    }
  }
  const coverage = add(results, "details", "");
  add(coverage, "summary", data.partial.length ? "Partial coverage · View sources" : "View sources searched");
  coverage.open = !!data.omitted.length;
  for (const [title, files] of [["Searched",data.searched], ["No passages sent",data.omitted],
                                ["Partial coverage",data.partial]]) {
    if (files.length) add(coverage, "p", title + " · " + files.join(", ")).className = "note";
  }
}

async function run(request, generate) {
  clearSearch();
  searching = true;
  updateControls();
  feedback.textContent = generate ? "Finding passages and checking citations…" : "Searching locally…";
  try {
    if (generate) {
      const data = await post("/ask", {...request, revision:prefs.revision});
      showAnswer(data, request.query);
    } else {
      const {results:groups, failed} = await post("/search", request);
      feedback.textContent = groups.length ? "Suggested passages. Check the original PDF before relying on them." : "No matches.";
      if (failed.length) feedback.textContent += " Could not search " + failed.join(", ") + ". Refresh and try again.";
      for (const group of groups) {
        const article = add(results, "article", "");
        add(article, "h3", group.name);
        for (const hit of group.hits) {
          const passage = add(article, "p", "");
          add(passage, "strong", "Page " + hit.page + (hit.review ? " · Review only" : ""));
          passage.append(hit.text);
        }
      }
    }
  } catch (error) {
    feedback.textContent = error.message;
  } finally {
    if (generate) prefs = await post("/settings").catch(() => null);
    searching = false;
    updateControls();
    if (refreshLater) refresh();
  }
}

byId("query").oninput = () => {
  const original = results.querySelector(".original");
  if (original) original.hidden = original.textContent === byId("query").value.trim();
};
byId("query").onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!ask.disabled) ask.form.requestSubmit(ask);
  }
};
document.querySelector("form").onsubmit = event => {
  event.preventDefault();
  if (searching || selection.disabled) return;
  const request = {query:byId("query").value.trim(), selected:selection.value};
  if (!request.query) { feedback.textContent = "Enter a question or keywords."; return; }
  if (event.submitter === byId("search")) return run(request, false);
  if (ask.disabled) return;
  request.ids = selectedItems().map(item => item.id);
  if (!prefs.enabled) settings(request);
  else run(request, true);
};
selection.onchange = () => { clearSearch(); updateControls(); };
byId("refresh").onclick = () => { clearSearch(); refresh(); };
refresh();
monitor();
