"""Serialized turns, reader preferences and revalidation of saved receipts."""
from datetime import datetime, date, timedelta
import base64
import hmac
import json
import os
import re
import secrets

from ..inspection_artifacts import canonical
from . import answers as a
from . import isolation, issue_summary, visual
from .library import Library, Problem, require, uid, PENDING
from .search import key


def month():
    return date.today().isoformat()[:7]


def label(item):
    return f"{item['name']} · {item['id'][:7]}"


def view(item, pages=()):
    failures = {}
    skipped = []
    for p in pages:
        reason = p.get("skip")
        if reason in isolation.RETRYABLE:
            failures.setdefault(reason, []).append(p["page"])
        elif reason:
            skipped.append(f"p. {p['page']} · {reason}")
    return dict(id=item["id"], name=label(item), status=item["status"], reason=item["reason"],
                gen=item["gen"] if item["status"] == "ready" else None, count=len(pages),
                skipped=skipped, failures=failures,
                usable=sum("text" in p for p in pages),
                first=next((p["page"] for p in pages if "text" in p), None),
                ads=[p["page"] for p in pages if "text" in p and
                     any(k == "advertisement" for k, _ in p["excluded"])],
                ocr=[p["page"] for p in pages if p.get("ocr")],
                incomplete=[p["page"] for p in pages if any(k == "line" for k, _ in p["excluded"])],
                omitted=[p["page"] for p in pages if any(k == "image" for k, _ in p["excluded"])])


class Reader(Library):
    provider = a.OpenAI()
    preview_key = secrets.token_bytes(32)

    def settings(self, cid):
        pref = self.one("SELECT * FROM collections WHERE id=?", cid)
        global_pref = self.one("SELECT * FROM settings WHERE id=1")
        spent = self.one("SELECT coalesce(sum(amount),0) total FROM spending WHERE month=?", month())
        reset = (date.today().replace(day=28) + timedelta(days=4)).replace(day=1)
        unknown = bool(self.rows("SELECT id FROM spending WHERE month=? AND amount<0", month()))
        return dict(hosted=pref["provider"] == a.PROVIDER, provider=a.PROVIDER,
                    revision=[pref["revision"], global_pref["revision"], key(a.PROVIDER)],
                    cap=global_pref["cap"], spent=-1 if unknown else spent["total"], reset=str(reset))

    def configure(self, cid, revision, enabled, cap):
        require(self.settings(cid)["revision"] == revision and type(enabled) is bool)
        if enabled:
            require(type(cap) is int and -1 <= cap <= 10**15, "Choose a spending limit or uncapped.")
            self.db.execute("UPDATE settings SET cap=?,revision=revision+1", (cap,))
        self.db.execute("UPDATE collections SET provider=?,revision=revision+1 WHERE id=?",
                        (a.PROVIDER if enabled else None, cid))

    def move(self, cid, batch):
        rows = self.rows("SELECT * FROM items WHERE cid=? AND batch=?", cid, batch)
        require(rows)
        destination = self.create("Local imports")
        moved = []
        for item in rows:
            if item["duplicate"]:
                continue
            require(item["source"], "Finish the uploads first.")
            new = uid()
            self.register(destination["cid"], uid(), [[new, item["name"]]])
            self.upload(destination["cid"], new, self.original(item))
            self.db.execute("UPDATE items SET cid=NULL,status='moved',gen=NULL WHERE id=?", (item["id"],))
            moved.append(item["id"])
        require(moved, "These files were already here. No new copies to move.")
        self.db.execute("UPDATE collections SET revision=revision+1 WHERE id=?", (cid,))
        sent = any(set(moved).intersection(json.loads(t["scope"])["selected"])
                   for t in self.rows("SELECT scope FROM turns JOIN spending USING(id)"))
        return dict(destination, sent=sent)

    def verify(self, cid, refs):
        verified = {}
        for ref in refs:
            doc = ref["doc"]
            if doc not in verified:
                item = self.item(cid, doc)
                verified[doc] = item, self.checked(item, check_index=False)[0]
            item, report = verified[doc]
            require(1 <= ref["page"] <= len(report["pages"]), "Source page unavailable.")
            page = report["pages"][ref["page"]-1]
            if "visual" in ref:
                require(ref == visual.receipt(item, page), "Visual source changed.")
                continue
            require("text" in page and ref["cid"] == cid and report["source"] == ref["source"]
                    and page.get("ocr", False) == ref.get("ocr", False)
                    and page.get("sha") == ref["sha"] and 0 <= ref["start"] < ref["end"] <= len(page["text"])
                    and page["text"][ref["start"]:ref["end"]] == ref["text"]
                    and key(ref["text"]) == ref["quote"], "Source no longer verified.")

    def history(self, cid, tid):
        turns = []
        for row in self.rows("SELECT * FROM turns WHERE thread=? ORDER BY rowid", tid):
            answer = json.loads(row["answer"]) if row["answer"] else {"status": "Working…"}
            try:
                self.verify(cid, answer.get("context", []))
            except Problem:
                answer = {"status": "Source unavailable or rechecking. Answer hidden."}
            turns.append(dict(id=row["id"], stamp=row["stamp"], question=row["question"],
                              scope=json.loads(row["scope"]), status=answer["status"],
                              imageFailures=answer.get("imageFailures", []),
                              magazine=answer.get("magazine"), summary=answer.get("summary"),
                              parts=answer.get("parts", []), searched=answer.get("searched", []),
                              gaps=answer.get("gaps", [])))
        return turns

    def state(self, cid=None, tid=None):
        with self.lock, self.db:
            collections = self.rows("SELECT id,name FROM collections ORDER BY rowid")
            if not collections:
                self.create("My library")
                return self.state()
            cid = cid or collections[0]["id"]
            threads = self.rows("SELECT id FROM threads WHERE cid=? ORDER BY rowid DESC", cid)
            require(threads)
            tid = tid or threads[0]["id"]
            thread = self.one("SELECT * FROM threads WHERE cid=? AND id=?", cid, tid)
            docs = []
            for item in self.items(cid):
                pages = []
                if item["status"] in {"ready", "no_pages"}:
                    try:
                        pages = self.checked(item)[0]["pages"]
                    except Problem:
                        item = self.item(cid, item["id"])
                docs.append(view(item, pages))
                if item["status"] == "ready":
                    docs[-1]["summaryPlan"] = issue_summary.plan(docs[-1])
            return dict(cid=cid, tid=tid, collections=collections, threads=threads, docs=docs,
                        selection=json.loads(thread["selection"] or "null"),
                        settings=self.settings(cid), turns=self.history(cid, tid),
                        available=bool(self.search and self.worker))

    def select(self, cid, tid, ids):
        if ids is not None:
            require(type(ids) is list and len(set(ids)) == len(ids)
                    and set(ids) <= {i["id"] for i in self.items(cid)})
        require(self.db.execute("UPDATE threads SET selection=? WHERE cid=? AND id=?",
                                (canonical(ids), cid, tid)).rowcount)

    def freeze(self, cid, tid, request):
        thread = self.one("SELECT * FROM threads WHERE cid=? AND id=?", cid, tid)
        selection = json.loads(thread["selection"] or "null")
        require(request["selection"] == selection)
        last = self.rows("SELECT id,answer FROM turns WHERE thread=? ORDER BY rowid DESC LIMIT 1", tid)
        require((last[0]["id"] if last else None) == request["last"]
                and (not last or last[0]["answer"]), "Another turn is pending or finished. Refresh first.")
        docs = self.items(cid)
        snapshot = request["snapshot"]
        ids = [r[0] for r in snapshot]
        require(ids == [d["id"] for d in docs[:len(ids)]])
        requested = ids if selection is None else selection
        require(set(requested) <= set(ids))
        chosen, groups = [], []
        for ident in requested:
            _, state, gen = snapshot[ids.index(ident)]
            item = docs[ids.index(ident)]
            pages = []
            if state == "ready":
                require(item["status"] == state and item["gen"] == gen)
                report, spans = self.checked(item)
                pages = report["pages"]
                groups.append(spans)
            else:
                require(gen is None and (state in PENDING or state == item["status"]))
                if state == "no_pages":
                    pages = self.checked(item)[0]["pages"]
                item = dict(item, status=state, gen=None)
            chosen.append(view(item, pages))
        require(groups, "Select a ready PDF. Your draft is still here.")
        require(self.search, "Local search unavailable. Restart the reader.")
        scope = dict(selected=requested, docs=chosen, hosted=request["hosted"])
        return scope, groups, json.loads(last[0]["answer"]) if last else None

    def reserve(self, cid, rid, revision, body, *, image=False, magazine=False, summary=False):
        settings = self.settings(cid)
        require(settings["hosted"] and revision == settings["revision"],
                "Hosted settings changed. Check them before asking again.")
        cap = settings["cap"]
        limit = 45_000_000 if magazine else 18_000_000 if image else a.MAX_REQUEST
        if summary:
            limit = issue_summary.MAX_REQUEST
        require(type(cap) is int and cap >= -1 and len(body) <= limit)
        try:
            maximum = a.bounds(len(body))  # Also checks rate validity.
            if image or magazine or summary:
                maximum = a.IMAGE_RESERVE
        except Problem:
            require(cap == -1 and not (image or magazine or summary), "Pricing unavailable. Capped and image requests are paused.")
            maximum = -1
        require(cap == -1 or (settings["spent"] + maximum <= cap and not self.rows(
            "SELECT id FROM spending WHERE month=? AND amount<0", month())),
            "Monthly limit reached or cost unavailable. Use local search.")
        require(not isinstance(self.provider, a.OpenAI) or os.environ.get("OPENAI_API_KEY"),
                "Server key unavailable. Use local search.")
        with self.db:
            self.db.execute("INSERT INTO spending VALUES(?,?,?,0)", (rid, month(), maximum))

    def visual_source(self, request):
        cid = request["cid"]
        scope, groups, _ = self.freeze(cid, request["tid"], request)
        require(len(groups) == 1, "Select one ready PDF for visual search.")
        require(request["revision"] == self.settings(cid)["revision"],
                "Settings changed. Find the page again.")
        item = self.item(cid, groups[0][0]["doc"])
        return scope, item, self.checked(item, check_index=False)[0], self.original(item)

    def find_visual(self, request):
        require(0 < len(request["question"].strip()) <= 1000 and "proof" not in request
                and "visual" not in request and type(request["hosted"]) is bool)
        with self.lock:
            _, item, report, raw = self.visual_source(request)
        ranked, failed = visual.rank(request["question"], raw, report, item["gen"], visual.RUNTIME/"index")
        for index, number in enumerate(ranked):
            page = report["pages"][number-1]
            try:
                image = visual.masked(raw, page)
            except (isolation.WorkerError, Problem):
                failed.append(number)
                continue
            with self.lock:
                self.visual_source(request)
                ref = visual.receipt(item, page)
                self.verify(request["cid"], [ref])
                fields = dict(visual=ref, imageFailures=failed)
                proof = visual.seal(self.preview_key, {**request, **fields}, image)
            w, h, rgb = image
            return dict(fields, name=label(item), proof=proof, count=report["count"],
                        searched=len(ranked)-index,
                        width=w, height=h, rgb=base64.b64encode(rgb).decode())
        raise Problem("Preview failed. Check the signed helper or use text search.")

    def ask(self, request, *, image=False, magazine=False, summary=False):
        rid, cid, tid = request["id"], request["cid"], request["tid"]
        q, hosted = request["question"], request["hosted"]
        require(re.fullmatch("[a-f0-9]{32}", rid) and type(hosted) is bool
                and 0 < len(q.strip()) <= 1000, "Enter a question of up to 1,000 characters.")
        with self.lock, self.db:
            require(image == ("visual" in request))
            require(magazine == ("magazine" in request))
            require(summary == ("summary" in request))
            old = self.rows("SELECT * FROM turns WHERE id=?", rid)
            if old:
                require(old[0]["request"] == key(request) and old[0]["answer"])
                return
            scope, groups, prior = self.freeze(cid, tid, request)
            if magazine or summary:
                require(not image and hosted and len(groups) == 1,
                        "Choose one ready PDF and enable hosted answers.")
                if summary:
                    doc = next(d for d in scope["docs"] if d["status"] == "ready")
                    require(not magazine and request["summary"] == issue_summary.plan(doc),
                            "Issue details changed. Confirm the summary again.")
                else:
                    require(request["magazine"] == "auto-4-v1")
                settings = self.settings(cid)
                require(settings["hosted"] and settings["revision"] == request["revision"],
                        "Hosted settings changed. Check them before asking again.")
            if image:
                require(hosted and len(groups) == 1 and groups[0][0]["doc"] == request["visual"]["doc"])
                self.verify(cid, [request["visual"]])
            self.db.execute("INSERT INTO turns VALUES(?,?,?,?,?,?,NULL)",
                            (rid, tid, datetime.now().isoformat(timespec="minutes"),
                             key(request), q, canonical(scope)))
        try:
            if summary:
                result = issue_summary.summarize(self, request, groups[0][0])
            elif magazine:
                result = self.magazine_answer(request, groups[0][0], prior)
            elif image:
                result = self.image_answer(request)
            else:
                result = self.answer(request, scope, groups, prior)
        except Problem as exc:
            result = dict(status=str(exc))
        except Exception:
            result = dict(status="Processing failed. Check search or provider settings before retrying.")
        with self.lock, self.db:
            self.db.execute("UPDATE turns SET answer=? WHERE id=?", (canonical(result), rid))

    def check_dispatch(self, request, refs):
        cid, tid = request["cid"], request["tid"]
        self.verify(cid, refs)
        thread = self.one("SELECT selection FROM threads WHERE cid=? AND id=?", cid, tid)
        latest = self.one("SELECT id, answer FROM turns WHERE thread=? ORDER BY rowid DESC LIMIT 1", tid)
        require(latest["id"] == request["id"] and latest["answer"] is None
                and json.loads(thread["selection"] or "null") == request["selection"],
                "Chat or selection changed. Ask again to use the current issue.")

    def magazine_answer(self, request, span, prior):
        cid, tid, rid = request["cid"], request["tid"], request["id"]
        q = request["question"]
        previous, prior_question, prior_refs = [], "", []
        with self.lock:
            item = self.item(cid, span["doc"])
            require(item["gen"] == span["gen"])
            report = self.checked(item, check_index=False)[0]
            raw = self.original(item)
            if (prior and prior.get("magazine") and prior.get("parts")
                    and visual.FOLLOW_UP.search(q) and prior["searched"] == [item["id"]]):
                prior_refs = prior["context"]
                self.verify(cid, prior_refs)
                prior_question = self.one("SELECT question FROM turns WHERE id=? AND thread=?",
                                          request["last"], tid)["question"]
                previous = list(dict.fromkeys(ref["page"] for part in prior["parts"] for ref in part["refs"]))

        images, refs, info, failed = visual.select_images(q, raw, report, item, previous, prior_question)
        body = a.render_magazine(q, images, prior_question)
        with self.lock:
            self.check_dispatch(request, refs + prior_refs)
            self.reserve(cid, rid, request["revision"], body, magazine=True)
            pending = self.provider.send(body)
        result = dict(context=refs, searched=[item["id"]], magazine=info, imageFailures=failed)
        try:
            reply, status = self.finish_visual(request, pending, refs, a.MAGAZINE_TOKENS)
            parts = a.magazine_parts(reply, refs)
        except Problem as exc:
            return dict(result, status=str(exc))
        except Exception:
            return dict(result, status="No confirmed response. Check spending before asking again.")
        if not parts:
            status = "Insufficient evidence on the selected pages. Try naming a heading."
        elif reply["incomplete"]:
            status = "Partial answer · Some details were missing from the selected pages."
        return dict(result, status=status, parts=parts)

    def image_answer(self, request):
        cid, rid, ref = request["cid"], request["id"], request["visual"]
        with self.lock:
            item = self.item(cid, ref["doc"])
            report = self.checked(item, check_index=False)[0]
            raw = self.original(item)
        image = visual.masked(raw, report["pages"][ref["page"]-1])
        body = a.render_image(request["question"], visual.png(image))
        with self.lock:
            self.verify(cid, [ref])
            thread = self.one("SELECT selection FROM threads WHERE cid=? AND id=?", cid, request["tid"])
            require(json.loads(thread["selection"] or "null") == request["selection"]
                    and hmac.compare_digest(visual.seal(self.preview_key, request, image), request["proof"]),
                    "Preview changed. Find the page again before sending.")
            self.reserve(cid, rid, request["revision"], body, image=True)
            pending = self.provider.send(body)
        reply, status = self.finish_visual(request, pending, [ref], a.IMAGE_TOKENS)
        require(set(reply) == {"answer"} and isinstance(reply["answer"], str) and reply["answer"].strip(),
                "No readable visual answer. Check the source page.")
        return dict(status=status, context=[ref], searched=[ref["doc"]],
                    imageFailures=request["imageFailures"],
                    parts=[dict(kind="visual", text=reply["answer"], refs=[ref])])

    def finish_visual(self, request, pending, refs, output_limit):
        cid, rid = request["cid"], request["id"]
        reply, usage = self.provider.receive(pending)
        inputs, outputs = usage["input_tokens"], usage["output_tokens"]
        with self.lock, self.db:
            if (type(inputs) is int and type(outputs) is int and 0 <= inputs <= 1_050_000
                    and 0 <= outputs <= output_limit):
                rates = a.RATES if inputs <= 272_000 else (200, 750)
                amount = inputs*rates[0] + outputs*rates[1]
                self.db.execute("UPDATE spending SET amount=?,settled=1 WHERE id=?", (amount, rid))
            self.verify(cid, refs)
            status = "Visual answer · Check the figures on the page"
            if self.settings(cid)["revision"] != request["revision"]:
                status += " · Sent before settings changed"
        return reply, status

    def answer(self, request, scope, groups, prior):
        cid, rid, q = request["cid"], request["id"], request["question"]
        if re.search(r"\b(exhaustive|every instance|complete list|prove .*absen)", q, re.I):
            return dict(status="Search can miss passages. Narrow the question or search a specific term.")
        resolved = a.resolve(q, groups, prior)
        if resolved is None:
            return dict(status="Which site or issue do you mean? Please name it.")
        groups, terms, parents = resolved
        searched = [g[0]["doc"] for g in groups]
        with self.lock:
            self.verify(cid, parents)
            if request["hosted"]:
                settings = self.settings(cid)
                require(settings["hosted"] and settings["revision"] == request["revision"],
                        "Hosted answers are off or settings changed. Try local search.")
            spans, hits, omitted = a.retrieve(self, groups, q, terms)
        result = dict(searched=searched, hits=hits, context=spans+parents, subjects=[])
        partial = omitted or any(d["status"] != "ready" or d["usable"] < d["count"] or d.get("incomplete") or d.get("ocr")
                                 for d in scope["docs"])
        if not spans:
            return dict(result, gaps=searched, status="Insufficient evidence. Try a narrower question.")
        if request["hosted"]:
            if len(groups) > 1 and any(not batch for batch in hits):
                partial = True
            body = a.render(q, terms, spans)
            with self.lock:
                self.verify(cid, result["context"])
                for g in groups:
                    require(self.item(cid, g[0]["doc"])["gen"] == g[0]["gen"])
                self.reserve(cid, rid, request["revision"], body)
                pending = self.provider.send(body)
            reply, usage = self.provider.receive(pending)
            counts = [usage["input_tokens"], usage["output_tokens"]]
            if (all(type(c) is int and c >= 0 for c in counts)
                    and counts[0] <= len(body) + 2048 and counts[1] <= a._OUTPUT_TOKENS):
                amount = sum(c*r for c, r in zip(counts, a.RATES))
                with self.lock, self.db:
                    self.db.execute("UPDATE spending SET amount=?,settled=1 WHERE id=? AND amount>=0",
                                    (amount, rid))
            parts, invalid = a.validate(reply, spans)
            covered = {r["doc"] for p in parts for r in p["refs"]}
            result["gaps"] = [doc for doc in searched if doc not in covered]
            status = a.outcome(parts, partial or invalid or bool(result["gaps"]))
            with self.lock:
                if self.settings(cid)["revision"] != request["revision"]:
                    status += " · Sent before settings changed"
        else:
            parts = [dict(kind="match", text="", refs=[s]) for s in spans]
            status = "Local matches" + (" · partial coverage" if partial else "")
        with self.lock:
            self.verify(cid, result["context"])
        for doc in searched:
            refs = [r for p in parts for r in p["refs"] if r["doc"] == doc]
            sites = [r for r in refs if re.search(r"\b\w+ site\b", r["text"], re.I)]
            names = {m.lower() for r in sites for m in re.findall(r"\b\w+ site\b", r["text"], re.I)}
            if len(names) == 1:
                phrase = re.search(r"\b\w+ site\b", sites[0]["text"], re.I)[0]
                if sites[0]["text"].count(phrase) == 1:
                    result["subjects"].append(a.support(sites[0], phrase))
            elif len(searched) == 1 and parents:
                result["subjects"] = parents
        # A site ordinal is defined by delivered order, not by retrieval rank.
        delivered = list(dict.fromkeys(r["doc"] for p in parts for r in p["refs"]))
        result["subjects"].sort(key=lambda r: delivered.index(r["doc"]))
        if (len(result["subjects"]) != len(searched)
                or len({r["text"].lower() for r in result["subjects"]}) != len(searched)):
            result["subjects"] = []
        return dict(result, status=status, parts=parts)

    def page(self, cid, tid, doc, page, turn=None, part=None, ref=None):
        with self.lock:
            item = self.item(cid, doc)
            require(item["status"] == "ready", "Source unavailable or rechecking.")
            report = self.checked(item, check_index=False)[0]
            citation = None
            if turn:
                row = self.one("""SELECT answer FROM turns JOIN threads ON threads.id=turns.thread
                               WHERE turns.id=? AND thread=? AND cid=?""", turn, tid, cid)
                answer = json.loads(row["answer"])
                if answer.get("magazine") or answer.get("summary"):
                    self.verify(cid, answer["context"])
                citation = answer["parts"][part]["refs"][ref]
                require(citation["doc"] == doc)
                self.verify(cid, [citation])
                page = page or citation["page"]
            require(1 <= page <= len(report["pages"]), "Page unavailable.")
            raw = self.original(item)
        w, h, rgb = isolation.preview(raw, page)
        with self.lock:
            current = self.item(cid, doc)
            require(current["gen"] == item["gen"] and self.original(current) == raw)
        return dict(page=page, count=len(report["pages"]), name=label(item),
                    width=w, height=h, citation=citation), rgb
