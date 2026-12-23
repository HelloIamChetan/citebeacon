"""Build the two public guides from the same reviewed topic list."""
import argparse
import html
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[4]
TOPICS = ("architecture", "flows", "permissions", "api", "integrations",
          "variables", "TESTS", "BACKLOG")


def build():
    md = ["# CiteBeacon reader guide", "Read the guide here or open `primer.html` offline."]
    nav, sections = [], []
    for i, topic in enumerate(TOPICS, 1):
        path = f"docs/{topic}.md"
        source = ROOT / path
        if source.is_symlink() or not source.resolve().is_relative_to(ROOT):
            raise SystemExit(f"Unexpected source location for {path}")
        heading, *paragraphs = source.read_text(encoding="utf-8").strip().split("\n\n")
        if not heading.startswith("# ") or not paragraphs:
            raise SystemExit(f"Expected title and paragraphs in {path}")
        title = heading[2:]
        md.extend([f"## {title}", *paragraphs, f"[Source topic]({path})"])
        safe = html.escape(title)
        nav.append(f'<li><a href="#{topic}">{safe}</a></li>')
        body = "".join("<p>" + re.sub(r"`([^`]+)`", r"<code>\1</code>", html.escape(p))
                       + "</p>" for p in paragraphs)
        sections.append(f'<section id="{topic}"><small>{i:02} / {len(TOPICS):02}</small>'
                        f'<h2>{safe}</h2>{body}<a href="#top">Contents</a></section>')
    page = (ROOT / "templates/primer.html").read_text(encoding="utf-8")
    for key, parts in (("contents", nav), ("sections", sections)):
        marker = "{{" + key + "}}"
        if page.count(marker) != 1:
            raise SystemExit(f"Expected one {marker} in template")
        page = page.replace(marker, "\n".join(parts))
    return {"primer.md": "\n\n".join(md) + "\n", "primer.html": page}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, content in build().items():
        target = ROOT / name
        if target.is_symlink():
            raise SystemExit(f"Unexpected symlink at {name}")
        if args.check:
            if not target.is_file() or target.read_text(encoding="utf-8") != content:
                raise SystemExit(f"Refresh {name}")
        else:
            target.write_text(content, encoding="utf-8")
    for path in [ROOT / "AGENTS.md", ROOT / "README.md", ROOT / "primer.md",
                 *ROOT.glob("knowledge/*.md"), *ROOT.glob("docs/*.md")]:
        for link in re.findall(r"\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if link.startswith(("https://", "http://", "#")):
                continue
            dest = (path.parent / link.split("#")[0]).resolve()
            if not dest.is_relative_to(ROOT) or not dest.exists():
                raise SystemExit(f"Missing target in {path.name} for {link}")
    print("Both guides and local links checked.")


if __name__ == "__main__":
    main()
