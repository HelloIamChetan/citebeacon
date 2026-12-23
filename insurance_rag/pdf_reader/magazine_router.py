"""Deterministic routing over a single magazine's hybrid ranks."""
from collections import Counter
from dataclasses import dataclass
import re

SPECIFIC = set("""what when where which who how why explain revenue sales profit margin
    margins price ratio earnings growth risks risk acquisitions dividend eps cagr roe roce fy""".split())
STOP = set("the this that with from about growth company stock".split())
COMPARE = re.compile(r"^(?:compare|comparison of|differences? between)\b *")
OVERVIEW = re.compile(r"^(?:tell me about|summari[sz]e|summary of|overview of|give me an overview of)\b *")


def normalize(text: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", (text or "").casefold()))


def substantive(topic: str) -> bool:
    return any(len(w) >= 4 and w.isalpha() and w not in STOP for w in topic.split())


def subjects(query: str) -> list[str] | None:
    text = normalize(query)
    rest, prefix = COMPARE.subn("", text)
    if not prefix and not re.search(r"\b(?:vs|versus)\b", text):
        return None
    separator = r"\b(?:vs|versus|and|with|to)\b" if prefix else r"\b(?:vs|versus)\b"
    parts = [part.strip() for part in re.split(separator, rest)]
    return parts if 2 <= len(parts) <= 4 and all(map(substantive, parts)) else []


def owner(c):
    return c["article"] if not c["inferred_article"] else None


def matches(article, topic):
    return any(f" {topic} " in f" {normalize(article['fields'][field]['value'])} "
               for field in ("title", "subtitle"))


@dataclass(frozen=True)
class Route:
    mode: str
    reason: str
    articles: tuple[str, ...] = ()


def route(query, records, ranked, rank_subjects, chunks_only=False) -> Route:
    window = ranked[:20]
    direct = [a for n, _, _ in window if (a := owner(records[n]))]
    counts = Counter(a["id"] for a in direct)
    leader, hits = counts.most_common(1)[0] if counts else (None, 0)
    support = f"Leading article · {hits}/{len(window)} direct hits"

    def chunks(reason):
        return Route("chunks", f"{support} · {reason}")

    if chunks_only:
        return chunks("manual selection")
    parts = subjects(query)
    if parts is not None:
        if not parts:
            return chunks("unclear comparison subjects")
        selected, summary = [], []
        for topic, results in zip(parts, rank_subjects(parts), strict=True):
            candidates = Counter(a["id"] for n, _, _ in results[:20]
                                 if (a := owner(records[n])) and matches(a, topic))
            summary.append(f"{topic} · {sum(candidates.values())}/{len(results[:20])} hits "
                           f"across {len(candidates)} matching articles")
            if len(candidates) == 1:
                selected.extend(candidates)
        details = " / ".join(summary)
        if len(set(selected)) != len(parts):
            return chunks(f"missing or ambiguous comparison · {details}")
        return Route("comparison", details, tuple(selected))

    topic, prefix = OVERVIEW.subn("", normalize(query))
    if SPECIFIC.intersection(topic.split()) or re.search(r"\d", topic):
        return chunks("specific question or metric")
    if not substantive(topic) or (not prefix and len(topic.split()) > 6):
        return chunks("unclear topic")
    if len(window) < 20 or hits < 12:
        return chunks("requires 12 direct hits in a full top 20")
    article = next(a for a in direct if a["id"] == leader)
    if not matches(article, topic):
        return chunks("topic absent from leading title and subtitle")
    return Route("article", f"{support} · broad topic matches title or subtitle", (leader,))


def members(records, article_id):
    return [n for n in sorted(records) if (a := owner(records[n])) and a["id"] == article_id]


def editorial_page(page, article_id: str) -> bool:
    """Allow page-level navigation only when the whole editorial page agrees."""
    classification = page["classification"]
    if (classification["label"] != "editorial" or classification["action"] != "keep_editorial"
            or classification["regions"]):
        return False
    blocks = page["blocks"]
    if not any(b["type"] == "paragraph" for b in blocks):
        return False
    for block in blocks:
        links = [link for link in (block["article"], block.get("inferred_article")) if link]
        if links != [article_id]:
            return False
    return True


def reading_context(records, pages, article_id: str) -> tuple[list[int], list[int]]:
    """Supplement direct members without assigning new owners or voting."""
    eligible = {p["page"] for p in pages if editorial_page(p, article_id)}
    inferred, figures = [], []
    for n in sorted(records):
        c = records[n]
        if c["article"]:
            continue
        link = c["inferred_article"]
        if isinstance(link, dict) and link.get("id") == article_id:
            inferred.append(n)
        elif not link and c["grid"] and c["pdf_page"] in eligible:
            figures.append(n)
    return inferred, figures
