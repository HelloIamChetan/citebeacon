"use strict";
const $ = id => document.getElementById(id);
const uid = () => crypto.randomUUID().replaceAll("-", "");
const meta = name => document.querySelector('meta[name="' + name + '"]').content;
const headers = {"X-Reader":meta("session"), "X-CSRF":meta("csrf")};
const drafts = new Map();
let state, timer, loading = 0, sending = false, uploading = false, batch, source, returnFocus;
let savedSettings, lastDocs, lastTurns, preview, summaryRequest;

function message(text) {
  $("notice").hidden = !text;
  $("notice").textContent = text;
}
function guard(fn) {
  return async event => {
    try {
      message("");
      await fn(event);
    } catch (err) {
      if ($("settings").open) $("settingError").textContent = err.message;
      else message(err.message);
    }
  };
}
async function call(path, body, extra = {}) {
  const upload = path === "upload";
  const response = await fetch("/" + path, {
    method:"POST", body:upload ? body : JSON.stringify(body),
    headers:{...headers, ...extra, "Content-Type":upload ? "application/pdf" : "application/json"}
  });
  const data = await response.json();
  if (!response.ok) throw Error(data.error || "Refresh the reader and try again.");
  return data;
}
function el(tag, text, parent) {
  const node = document.createElement(tag);
  node.textContent = text;
  parent.append(node);
  return node;
}
function action(parent, text, fn) {
  const b = el("button", text, parent);
  b.onclick = guard(fn);
  return b;
}
function ids() { return {cid:state.cid, tid:state.tid}; }
const pending = d => ["uploading","checking","rechecking","indexing"].includes(d.status);
const selected = d => state.selection === null || state.selection.includes(d.id);
const ready = d => selected(d) && d.status === "ready";
function counts(docs) {
  const n = docs.filter(d => d.status === "ready").length;
  const wait = docs.filter(pending).length;
  return n + " ready · " + wait + " processing · " + (docs.length-n-wait) + " excluded";
}
function coverage(parent, d) {
  const failures = Object.entries(d.failures || {});
  if (failures.length) {
    const details = el("details","",parent);
    el("summary","Pages available to retry",details);
    failures.forEach(([reason, pages]) => el("p",reason + " · " + pages.join(", "),details));
  }
  if (d.ads?.length) {
    const details = el("details","",parent);
    el("summary","Advertisements skipped",details);
    el("p","Article text kept on pages " + d.ads.join(", "),details);
  }
  if (d.ocr?.length) {
    const details = el("details","",parent);
    el("summary","Text read from images (OCR)",details);
    el("p","Check names and numbers against the original on pages " + d.ocr.join(", "),details);
  }
  if (d.incomplete?.length) {
    const details = el("details","",parent);
    el("summary","Some text omitted",details);
    el("p","Check the original for footers, chart labels or unverified lines on pages " + d.incomplete.join(", "),details);
  }
  if (d.skipped.length || d.omitted.length) {
    const details = el("details","",parent);
    const summary = [];
    if (d.skipped.length) summary.push("Skipped pages");
    if (d.omitted.length) summary.push("Images omitted from text search");
    el("summary",summary.join(" · "),details);
    d.skipped.forEach(line => el("p",line,details));
    if (d.omitted.length) el("p","Images omitted on pages " + d.omitted.join(", "),details);
  }
}
function options(id, items, value) {
  $(id).replaceChildren(...items.map(i => new Option(i.name,i.id,false,i.id === value)));
}
async function refresh(target = ids()) {
  clearTimeout(timer);
  const ticket = ++loading;
  const next = await call("state",target);
  if (ticket !== loading) return;
  if (state?.tid !== next.tid) {
    if (state) drafts.set(state.tid,$("question").value);
    $("question").value = drafts.get(next.tid) || "";
    $("viewer").hidden = true;
    lastDocs = lastTurns = null;
  }
  if (state?.cid !== next.cid) {
    $("warning").hidden = batch?.cid !== next.cid;
    $("progress").textContent = "";
  }
  state = next;
  options("collections",state.collections,state.cid);
  options("threads",state.threads.map((t,i) => ({...t,name:"Chat " + (state.threads.length-i)})),state.tid);
  const mode = state.settings.hosted ? "Hosted answers on" : "Local only";
  $("active").textContent = $("mode").textContent = mode;
  $("counts").textContent = counts(state.docs);
  $("all").checked = state.selection === null;
  const count = state.docs.filter(ready).length;
  $("scope").textContent = count ? "Question for " + count + (count === 1 ? " PDF" : " PDFs")
    : "Select a ready PDF to ask. Your draft will stay here.";
  $("local").disabled = $("ask").disabled = $("visual").disabled = $("magazine").disabled = !count || sending || !state.available;
  $("summarize").disabled = $("magazine").disabled;
  if (preview && !current(preview)) clearPreview();
  $("hint").textContent = count ? "Search for exact wording or describe what you need. Open a result to check its page."
    : "Add an issue to find passages and check them against the original pages.";
  if (!state.available) message("Processing unavailable. Check the signed helper and local search service, then restart.");
  const docKey = JSON.stringify([state.docs,state.selection]);
  if (docKey !== lastDocs) {
    lastDocs = docKey;
    $("docs").replaceChildren();
    state.docs.forEach(renderDoc);
    if (source && !state.docs.some(d => d.id === source.doc && d.status === "ready")) {
      $("viewer").hidden = true;
      source = null;
    }
  }
  const turnKey = JSON.stringify(state.turns);
  if (turnKey !== lastTurns) {
    lastTurns = turnKey;
    $("welcome").hidden = !!state.turns.length;
    $("turns").replaceChildren();
    state.turns.forEach(renderTurn);
    if (state.turns.at(-1)?.summary) $("turns").lastElementChild.scrollIntoView({block:"start"});
    else $("log").scrollTop = $("log").scrollHeight;
  }
  timer = setTimeout(guard(() => refresh()),state.docs.some(pending) ? 1000 : 8000);
}
function renderDoc(d) {
  const row = el("div","",$("docs"));
  const label = el("label","",row);
  label.className = "check";
  const box = el("input","",label);
  box.type = "checkbox";
  box.checked = selected(d);
  box.onchange = guard(() => select(state.docs.filter(x => x.id === d.id ? box.checked : selected(x)).map(x => x.id)));
  el("span",d.name,label);
  const searchable = d.count ? d.usable + " of " + d.count + " pages searchable" : "";
  el("small",[searchable, d.reason || d.status].filter(Boolean).join(" · "),row);
  coverage(row,d);
  if (d.status === "ready") action(row,"Preview",e => showPage({doc:d.id,page:d.first},e.target));
  const retryPages = Object.keys(d.failures).length > 0;
  if (retryPages || ["failed","missing"].includes(d.status)) {
    action(row,retryPages ? "Retry failed pages" : "Retry",async () => {
      await call("retry",{cid:state.cid,doc:d.id});
      await refresh();
    });
  }
  if (d.status === "interrupted") action(row,"Resume upload",() => {
    const picker = document.createElement("input");
    picker.type = "file";
    picker.accept = ".pdf";
    picker.onchange = guard(async () => {
      const file = picker.files[0];
      if (file.name !== d.name.slice(0,-10)) throw Error("Choose the same filename to resume.");
      await sendFile(state.cid,d.id,file);
      await refresh();
    });
    picker.click();
  });
}
function renderTurn(t) {
  const row = el("article","",$("turns"));
  el("h3",t.question,row);
  el("time",t.stamp.replace("T"," ") + " · " + t.status,row);
  const details = el("details","",row);
  el("summary",counts(t.scope.docs) + " · " + t.searched.length + " searched",details);
  for (const doc of t.scope.docs) {
    const searched = t.searched.includes(doc.id);
    const cited = t.parts.some(p => p.refs.some(r => r.doc === doc.id));
    el("p",doc.name + " · " + (searched ? "searched" : doc.status) + (cited ? " · cited" : ""),details);
    if (doc.ocr?.length || doc.incomplete?.length || doc.skipped.length || doc.omitted.length || doc.ads?.length || Object.keys(doc.failures || {}).length) {
      el("small",doc.name + " · " + doc.usable + " of " + doc.count + " pages searchable",row);
      coverage(row,doc);
    }
    if (t.gaps.includes(doc.id) || doc.status !== "ready") el("p",doc.name + " · no verified answer",row);
  }
  if (t.magazine) {
    const m = t.magazine;
    el("small",m.matched + " pages searched locally · Sent to OpenAI: " + m.sent.join(", ")
      + (m.followup ? " · Used previous question" : ""),row);
    if (m.missing.length) el("small","No text match for “" + m.missing.join("”, “") + "”. Check the images.",row);
  }
  if (t.summary) {
    const s = t.summary;
    el("small",s.sent.length + " of " + s.eligible + " eligible pages sent · "
      + (s.sent.length-s.uncited.length) + " cited",row);
    if (s.multiple) el("small","Each section summarizes its own page range. The issue was read in groups.",row);
    for (const [label,pages] of [["Sent to OpenAI",s.sent],["Sent but uncited",s.uncited],
      ["Could not render",s.failed],["Delivery uncertain",s.uncertain],["Not sent",s.unsent]]) {
      if (pages.length) el("p",label + " · " + pages.join(", "),details);
    }
  }
  if (t.imageFailures?.length) el("small","Visual search skipped pages " + t.imageFailures.join(", "),row);
  t.parts.forEach((part,i) => {
    if (part.window) el("small","PDF pages " + part.window.join("–"),row);
    if (part.heading) el("h4",part.heading,row);
    el(part.text ? "p" : "blockquote",part.text || part.refs[0].text,row);
    part.refs.forEach((r,j) => {
      const doc = t.scope.docs.find(d => d.id === r.doc);
      const open = e => showPage({doc:r.doc,turn:t.id,part:i,ref:j,page:null},e.target);
      if (t.summary) action(row,"p. " + r.page,open).className = "citation";
      else action(row,doc.name + " · p. " + r.page + (r.visual ? " · Chart or image" : r.ocr ? " · OCR" : ""),open);
    });
  });
  action(row,"Ask again",() => {
    clearPreview();
    $("question").value = t.question;
    $("question").focus();
  });
}
async function showPage(params, focus) {
  if (focus) returnFocus = focus;
  const target = ids();
  const data = await call("page",{...target,...params});
  if (target.tid !== state.tid) return;
  clearPreview();
  source = {...params,page:data.page};
  $("viewer").hidden = false;
  $("source").textContent = data.name;
  $("page").textContent = "Page " + data.page + " of " + data.count;
  $("excerpt").textContent = data.citation?.visual ? "Original page · The image sent to OpenAI had the footer and detected ads masked."
    : data.citation ? "Page " + data.citation.page + (data.citation.ocr ? " · OCR · Check figures against the original. " : " · ") + data.citation.text : "";
  $("prev").disabled = data.page === 1;
  $("next").disabled = data.page === data.count;
  drawPage(data);
  if (focus) $("back").focus();
}
function drawPage(data) {
  const canvas = $("raster");
  canvas.width = data.width;
  canvas.height = data.height;
  const ctx = canvas.getContext("2d");
  const pixels = ctx.createImageData(data.width,data.height);
  const rgb = atob(data.rgb);
  for (let i=0,j=0;i<rgb.length;) {
    for (let k=0;k<3;k++) pixels.data[j++] = rgb.charCodeAt(i++);
    pixels.data[j++] = 255;
  }
  ctx.putImageData(pixels,0,0);
  $("viewer").scrollTop = 0;
}
$("back").onclick = () => { clearPreview(); $("viewer").hidden = true; returnFocus?.focus(); };
$("prev").onclick = guard(() => showPage({...source,page:source.page-1}));
$("next").onclick = guard(() => showPage({...source,page:source.page+1}));
async function select(selection) {
  await call("select",{...ids(),ids:selection});
  await refresh();
}
$("all").onchange = guard(() => select($("all").checked ? null : []));
$("collections").onchange = guard(() => refresh({cid:$("collections").value}));
$("threads").onchange = guard(() => refresh({cid:state.cid,tid:$("threads").value}));
$("create").onclick = guard(async () => {
  const name = prompt("Collection name");
  if (name) await refresh(await call("create",{name}));
});
$("thread").onclick = guard(async () => refresh(await call("thread",{cid:state.cid})));
$("add").onclick = () => $("files").click();
async function sendFile(cid,doc,file) {
  return call("upload",file,{"X-Collection":cid,"X-Item":doc});
}
async function upload(files,targeted) {
  if (uploading || !files.length) return;
  if (files.some(f => !f.size || f.size > 50000000)) throw Error("Choose non-empty PDFs up to 50 MB each.");
  uploading = true;
  $("add").disabled = $("move").disabled = true;
  try {
    if (!targeted && (state.settings.hosted || state.docs.length))
      await refresh(await call("create",{name:"Local imports"}));
    const cid = state.cid;
    const items = files.map(f => [uid(),f.name]);
    const id = uid();
    await call("register",{cid,batch:id,files:items,revision:state.settings.revision});
    batch = state.settings.hosted ? {cid,batch:id} : null;
    $("warning").hidden = !state.settings.hosted;
    const duplicates = [];
    for (const [i,[doc,name]] of items.entries()) {
      $("progress").textContent = "Uploading " + (i+1) + " of " + items.length;
      try {
        if (await sendFile(cid,doc,files[i]) !== doc) duplicates.push(name);
      } catch (err) {
        await call("interrupt",{cid,doc});
        message(name + " · " + err.message);
      }
      await refresh();
    }
    $("progress").textContent = duplicates.length ? "Already here · " + duplicates.join(", ") : "";
  } finally {
    $("files").value = "";
    uploading = false;
    $("add").disabled = $("move").disabled = false;
  }
}
$("files").onchange = guard(() => upload([...$("files").files],true));
document.ondragover = e => {e.preventDefault(); $("drop").classList.toggle("drag",$("drop").contains(e.target));};
document.ondrop = guard(e => {
  e.preventDefault();
  $("drop").classList.remove("drag");
  return upload([...e.dataTransfer.files],$("drop").contains(e.target));
});
$("move").onclick = guard(async () => {
  const {cid,tid,sent} = await call("move",batch);
  await refresh({cid,tid});
  batch = null;
  if (sent) message("A previous request may already have included these files.");
});
function settings() {
  const s = state.settings;
  savedSettings = {cid:state.cid,revision:s.revision};
  $("settingError").textContent = "";
  $("off").textContent = s.hosted ? "Turn off hosted answers" : "Keep searching locally";
  $("enable").textContent = s.hosted ? "Save limit" : "Enable hosted answers";
  $("cap").value = s.cap === null || s.cap < 0 ? "" : s.cap/1e9;
  $("uncapped").checked = $("cap").disabled = s.cap === -1;
  $("usage").textContent = (s.spent < 0 ? "Cost unavailable" : "$" + (s.spent/1e9).toFixed(5) + " used or reserved")
    + (s.cap >= 0 && s.cap !== null ? " · $" + (Math.max(0,s.cap-s.spent)/1e9).toFixed(5) + " left" : "")
    + " · resets " + s.reset;
  $("settings").showModal();
}
$("uncapped").onchange = () => { $("cap").disabled = $("uncapped").checked; };
$("privacy").onclick = settings;
$("cancel").onclick = () => $("settings").close();
async function configure(enabled) {
  const noCap = $("uncapped").checked;
  if (enabled && !noCap && (!$("cap").value || !$("cap").checkValidity()))
    throw Error("Enter a monthly limit or choose no limit.");
  await call("configure",{...savedSettings,enabled,cap:noCap ? -1 : Math.round(Number($("cap").value)*1e9)});
  $("settings").close();
  await refresh();
}
$("off").onclick = guard(() => configure(false));
$("enable").onclick = guard(() => configure(true));
function request(hosted) {
  return {...ids(),id:uid(),question:$("question").value,hosted,revision:state.settings.revision,
    selection:state.selection,last:state.turns.at(-1)?.id ?? null,
    snapshot:state.docs.map(d => [d.id,d.status,d.gen])};
}
function current(req) {
  const now = request(state.settings.hosted);
  return Object.keys(now).every(k => k === "id" || JSON.stringify(req[k]) === JSON.stringify(now[k]));
}
function clearPreview() {
  if (!preview) return;
  preview = null;
  $("visualPanel").hidden = $("viewer").hidden = true;
  $("prev").hidden = $("next").hidden = false;
}
$("question").oninput = clearPreview;
async function perform(path, req) {
  if (sending) return;
  clearPreview();
  sending = true;
  $("summarize").disabled = true;
  $("magazine").disabled = $("visual").disabled = $("local").disabled = $("ask").disabled = true;
  $("visualStatus").hidden = false;
  $("visualStatus").textContent = path === "find-visual" ? "Searching page images on this Mac. The first search builds a local index and can take several minutes."
    : path === "summarize" ? "Preparing and summarizing " + req.summary.pages + " eligible pages. This can take several minutes."
    : path === "ask-magazine" ? "Searching the issue and gathering pages for a cited answer…"
    : path === "ask-image" ? "Asking OpenAI about the selected page…" : "Searching…";
  try {
    const data = await call(path,req);
    if (path === "find-visual") {
      if (!current(req)) throw Error("Question or selection changed. Find the page again.");
      drawPage(data);
      source = null;
      returnFocus = $("visual");
      preview = {...req,visual:data.visual,proof:data.proof,imageFailures:data.imageFailures};
      $("source").textContent = data.name;
      $("excerpt").textContent = req.question;
      $("page").textContent = "Page " + data.visual.page + " of " + data.count + " · " + data.searched + " images searched locally"
        + (data.imageFailures.length ? " · Could not use pages " + data.imageFailures.join(", ") : "");
      $("prev").hidden = $("next").hidden = true;
      $("visualPanel").hidden = $("viewer").hidden = false;
      $("sendImage").textContent = req.hosted ? "Send page to OpenAI" : "Set up hosted answers";
      $("back").focus();
    } else if (req.tid === state.tid && $("question").value === req.question) $("question").value = "";
  } finally {
    sending = false;
    $("visualStatus").hidden = true;
    await refresh();
  }
}
$("sendImage").onclick = guard(async () => {
  if (!preview || !current(preview)) throw Error("Find the page again before sending.");
  if (!preview.hosted) return settings();
  await perform("ask-image", preview);
});
function confirmSummary() {
  const issues = state.docs.filter(ready);
  if (issues.length !== 1) throw Error("Select one ready issue in the library to summarize.");
  if (!state.settings.hosted) return settings();
  const doc = issues[0], plan = doc.summaryPlan;
  const req = request(true);
  if (!req.question.trim()) req.question = "Summarize the entire magazine, excluding advertisements.";
  summaryRequest = {draft:$("question").value,req:{...req,summary:plan}};
  $("summaryIssue").textContent = doc.name + " · " + plan.pages + " of " + doc.count + " pages eligible";
  $("summaryQuestion").textContent = req.question;
  $("summaryCost").textContent = "Up to " + plan.batches + (plan.batches === 1 ? " request" : " requests")
    + " · $" + (plan.ceiling/1e9).toFixed(2) + " maximum. The reader adjusts each reservation to actual usage.";
  $("summaryDialog").showModal();
}
$("summarize").onclick = guard(confirmSummary);
$("summaryCancel").onclick = () => $("summaryDialog").close();
$("summarySend").onclick = guard(async () => {
  $("summaryDialog").close();
  const {req,draft} = summaryRequest;
  summaryRequest = null;
  if (!current({...req,question:draft})) throw Error("The issue or settings changed. Confirm the summary again.");
  await perform("summarize",req);
});
function wholeIssue(text) {
  return /\b(summary|summari[sz]e|overview|digest|recap|sum up)\b/i.test(text)
    && (/\b(magazine|issue|pdf|publication|document|all pages|whole thing)\b/i.test(text)
      || /^(?:please )?(?:summari[sz]e|summary|recap)(?: this)?[.!?]*$/i.test(text.trim()));
}
$("composer").onsubmit = guard(async e => {
  e.preventDefault();
  if ((e.submitter === $("magazine") || e.submitter === $("ask")) && wholeIssue($("question").value)) return confirmSummary();
  if (e.submitter === $("magazine")) {
    if (state.docs.filter(ready).length !== 1) throw Error("Select one ready issue in the library. Pages are chosen automatically.");
    if (!state.settings.hosted) return settings();
    return perform("ask-magazine",{...request(true),magazine:"auto-4-v1"});
  }
  if (e.submitter === $("visual")) {
    if (state.docs.filter(ready).length !== 1) throw Error("Select one ready PDF for visual search.");
    return perform("find-visual", request(state.settings.hosted));
  }
  const hosted = e.submitter === $("ask");
  if (hosted && !state.settings.hosted) return settings();
  await perform("ask",request(hosted));
});
guard(() => refresh({}))();
