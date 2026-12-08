"""Shared literature library served to LIT tasks.

One corpus of background papers is shared by all tasks. A task sees only documents whose fetched version date is
strictly before the task's cutoff, never its own target paper (excluded by id and aliases). Search is BM25 over title
and abstract; full text is read in deterministic pages of about 6000 characters (arXiv HTML text with LaTeX alttext for
math and bracketed section/paragraph anchors), or by PDF page for documents stored as PDF.
"""
from pathlib import Path
from html.parser import HTMLParser
from datetime import date
import math
import re

from .io import ProtocolError, contained, digest, file_hash, read_json
from .literature import LiteratureService, SharedCorpusView, original_abstract, pinned_source_ok

PAGE_CHARS = 6000

# arXiv (LaTeXML) section/paragraph anchors are kept in page text as [§S2.p3] so readers can cite a locator.
ANCHOR = re.compile(r"(?:S|A)\d+(?:\.(?:SS|SSS|p)\d+)*")


class _Text(HTMLParser):
    SKIP = {"script", "style", "nav", "header", "footer", "button", "svg"}
    BLOCK = {"p", "div", "section", "h1", "h2", "h3", "h4", "h5", "h6", "li", "tr", "table", "figcaption", "br", "blockquote", "pre"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out, self.skip, self.math = [], 0, 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag == "math":
            alt = dict(attrs).get("alttext")
            if not self.skip:
                self.out.append(" $" + alt + "$ " if alt else " [math] ")
            self.math += 1
        elif tag in self.BLOCK and not self.skip:
            self.out.append("\n")
            a = dict(attrs)
            if tag in ("section", "div") and ANCHOR.fullmatch(a.get("id") or ""):
                self.out.append("[§%s] " % a["id"])
            elif tag == "div" and "ltx_abstract" in (a.get("class") or "").split():
                self.out.append("[§abstract] ")

    def handle_endtag(self, tag):
        if tag in self.SKIP and self.skip:
            self.skip -= 1
        elif tag == "math" and self.math:
            self.math -= 1
        elif tag in self.BLOCK and not self.skip:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip and not self.math:
            self.out.append(data)


def html_text(raw: str) -> str:
    p = _Text()
    p.feed(raw)
    text = "".join(p.out)
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r"\n\s*\n\s*(\n\s*)+", "\n\n", text)
    return "\n".join(line.strip() for line in text.splitlines()).strip()


def paginate(text: str, size=PAGE_CHARS):
    """Deterministic pages at paragraph/line boundaries, never splitting inside a line unless unavoidable."""
    pages, cur = [], ""
    for line in text.split("\n"):
        while len(line) > size:
            if cur:
                pages.append(cur)
                cur = ""
            pages.append(line[:size])
            line = line[size:]
        if len(cur) + len(line) + 1 > size and cur:
            pages.append(cur)
            cur = ""
        cur = (cur + "\n" + line) if cur else line
    if cur:
        pages.append(cur)
    return pages


class _Meta(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.values = {}

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        if tag == "meta" and a.get("name", "").startswith("citation_"):
            self.values.setdefault(a["name"], a.get("content", ""))


def abs_meta(path: Path):
    p = _Meta()
    p.feed(path.read_text(encoding="utf8"))
    return p.values


class VersionDatedCorpusView(SharedCorpusView):
    """Same policy as SharedCorpusView, but the cutoff applies to the actual fetched version date,
    strictly before the cutoff (exclusive), and benchmark-target flags are excluded for the given ids."""
    def __init__(self, documents, cutoff, excluded_papers, *, excluded_aliases=(), allowed_versions=None):
        limit = date.fromisoformat(cutoff)
        keep = [d for d in documents if date.fromisoformat(d.get("version_date") or d["published_date"]) < limit]
        super().__init__(keep, cutoff, excluded_papers, excluded_aliases=excluded_aliases, allowed_versions=allowed_versions)
        by_id = {d["document_id"]: d for d in keep}
        for k, doc in self.docs.items():
            doc["version_date"] = by_id[k].get("version_date") or doc["published_date"]
        # BM25 index over title + verbatim abstract (the only text search sees); computed once per task view.
        self._tf, self._len = {}, {}
        df = {}
        for k, doc in self.docs.items():
            toks = re.findall(r"\w+", (doc["title"] + " " + doc["text"]).lower())
            tf = {}
            for t in toks:
                tf[t] = tf.get(t, 0) + 1
            self._tf[k], self._len[k] = tf, len(toks)
            for t in tf:
                df[t] = df.get(t, 0) + 1
        n = max(len(self.docs), 1)
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self._avg = (sum(self._len.values()) / n) if self.docs else 1.0

    def search(self, query, limit=10):
        """BM25 (k1=1.2, b=0.75) over title+abstract; results carry version and version_date."""
        if not isinstance(query, str) or isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 50:
            raise ProtocolError("Invalid search request")
        terms = set(re.findall(r"\w+", query.lower()))
        k1, b = 1.2, 0.75
        hits = []
        for key, doc in self.docs.items():
            tf, dl = self._tf[key], self._len[key]
            score = sum(self._idf[t] * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * dl / self._avg)) for t in terms if t in tf)
            if score > 0:
                hits.append((score, key, {"document_id": key, "title": doc["title"], "version": doc["version"],
                                          "version_date": doc["version_date"], "snippet": doc["text"][:500]}))
        return [x[2] for x in sorted(hits, key=lambda x: (-x[0], x[1]))[:limit]]


class SharedLibraryService(LiteratureService):
    def __init__(self, library_root, cutoff, excluded_papers=(), *, excluded_aliases=(), trace=None, corpus_file="corpus.json"):
        root = Path(library_root).resolve(strict=True)
        corpus = read_json(root / corpus_file)
        documents = [original_abstract(d, root) for d in corpus["documents"]]
        self.workspace = root
        self.corpus = VersionDatedCorpusView(documents, cutoff, set(excluded_papers), excluded_aliases=excluded_aliases)
        self.records = {d["document_id"]: dict(d) for d in documents if d["document_id"] in self.corpus.docs}
        self.trace = trace
        self._readers = {}
        self._html_pages = {}

    def read(self, document_id):
        # HTML-backed documents: same record as LiteratureService.read, but the page note must not say "PDF page"
        # (the result is completed before it is recorded, so the trace hash matches what the executor receives).
        if self.records.get(document_id, {}).get("fulltext_kind") != "arxiv_html":
            return super().read(document_id)
        result = self.corpus.read(document_id)  # policy check, as in LiteratureService.read
        result["text_kind"] = "verbatim_pinned_source_abstract"
        result["full_text_access"] = ("literature.read_page(document_id, page_number); one-based controller pages of the "
                                      "pinned arXiv HTML text (not PDF pages); page text carries bracketed anchor markers")
        return self._record("literature.read", {"document_id": document_id}, result)

    def read_page(self, document_id, page_number):
        self.corpus.read(document_id)  # policy before any source access
        row = self.records[document_id]
        if row.get("fulltext_kind") != "arxiv_html":
            return super().read_page(document_id, page_number)
        if isinstance(page_number, bool) or not isinstance(page_number, int) or page_number < 1:
            raise ProtocolError("Page number must be a positive integer")
        if document_id not in self._html_pages:
            source = contained(self.workspace, row["html_source_path"], must_exist=True)
            if not pinned_source_ok(self.workspace, row["html_source_path"], source, row["html_sha256"]):
                raise ProtocolError("Pinned HTML source changed")
            self._html_pages[document_id] = paginate(html_text(source.read_text(encoding="utf8")))
        pages = self._html_pages[document_id]
        if page_number > len(pages):
            raise ProtocolError("Page outside pinned source")
        text = pages[page_number - 1]
        result = {"document_id": document_id, "version": row["version"], "source_url": row["source_url"],
                  "source_sha256": row["html_sha256"], "page_number": page_number, "page_count": len(pages),
                  "page_text_hash": digest(text), "text": text,
                  "extraction_notice": ("Controller text extraction of the pinned arXiv HTML, split into ~%d-character pages; "
                                        "math is shown as LaTeX alttext; figures are not rendered. Page numbers are controller "
                                        "pages, not PDF pages. Bracketed markers beginning with § in this page text are the arXiv "
                                        "HTML section/paragraph anchors of the text that follows (S=section, SS=subsection, "
                                        "p=paragraph, A=appendix). To cite a passage, copy the nearest marker that precedes it on "
                                        "this page exactly; never construct an anchor that does not appear in the text." % PAGE_CHARS)}
        return self._record("literature.read_page", {"document_id": document_id, "page_number": page_number}, result)
