"""The AI Act as structured, searchable provisions.

The Regulation's PDF (OJ L, 2024/1689) is parsed into units the agent can name:
recitals ("Recital 179"), articles ("Article 26") and annexes ("Annex III", with
"Annex III 1" … "Annex III 8" for its eight areas). Each unit is split into
paragraph-level chunks ("Article 26(6)") for BM25 search.

Looking a provision up by its number is deterministic; only finding *which*
provision is relevant needs search. No embeddings and no API calls.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

_HEADER = re.compile(r"^(OJ L, \d+\.\d+\.\d{4}\s+EN|EN\s+OJ L, \d+\.\d+\.\d{4}|ELI: http\S+.*|\d+/\d+)$")
_ARTICLE = re.compile(r"^Article (\d+)$")
_ANNEX = re.compile(r"^ANNEX ([IVXL]+)$")
_RECITAL = re.compile(r"^\((\d+)\)\s+(.*)$")
_PARA = re.compile(r"^(\d+)\.\s+\S")
_STOP = set(
    "a an and are as at be by for from has have in into is it its of on or such that the their this to under which with "
    "shall may should where any other those these been were was not no all also".split()
)


@dataclass
class Unit:
    id: str  # "Article 26", "Annex III 4", "Recital 179"
    title: str
    page: int
    text: str


@dataclass
class Chunk:
    id: str  # "Article 26(6)"
    unit: str
    title: str
    page: int
    text: str


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in _STOP and len(t) > 1]


def _lines(pages: list[str]) -> list[tuple[str, int]]:
    out = []
    for n, page in enumerate(pages, 1):
        for line in page.splitlines():
            line = line.strip()
            if line and not _HEADER.match(line):
                out.append((line, n))
    return out


def _join(lines: list[tuple[str, int]]) -> str:
    text = "\n".join(line for line, _ in lines)
    return re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # re-join words hyphenated across lines


def parse(pages: list[str]) -> list[Unit]:
    """Pages of text -> recitals, articles and annexes, in document order."""
    lines = _lines(pages)
    units: list[Unit] = []

    # Article and annex headings: a line that is exactly "Article N" / "ANNEX X", numbered in sequence
    heads: list[tuple[int, str, str]] = []  # (line index, id, title)
    next_article = 1
    for i, (line, _) in enumerate(lines):
        m = _ARTICLE.match(line)
        if m and int(m.group(1)) == next_article and i + 1 < len(lines):
            heads.append((i, f"Article {next_article}", lines[i + 1][0]))
            next_article += 1
            continue
        m = _ANNEX.match(line)
        if m and next_article > 1 and i + 1 < len(lines):
            heads.append((i, f"Annex {m.group(1)}", lines[i + 1][0]))

    # Recitals: "(N) text" lines before Article 1, numbered in sequence
    first = heads[0][0] if heads else len(lines)
    rec_starts, n = [], 1
    for i in range(first):
        m = _RECITAL.match(lines[i][0])
        if m and int(m.group(1)) == n:
            rec_starts.append((i, n))
            n += 1
    for k, (i, num) in enumerate(rec_starts):
        end = rec_starts[k + 1][0] if k + 1 < len(rec_starts) else first
        body = lines[i:end]
        body[0] = (_RECITAL.match(body[0][0]).group(2), body[0][1])
        units.append(Unit(f"Recital {num}", "", lines[i][1], _join(body)))

    for k, (i, uid, title) in enumerate(heads):
        end = heads[k + 1][0] if k + 1 < len(heads) else len(lines)
        body = lines[i + 2 : end]
        page = lines[i][1]
        units.append(Unit(uid, title, page, _join(body)))
        if uid == "Annex III":  # its eight areas are cited on their own ("Annex III 4(a)")
            units += _annex_points(uid, title, body)
    return units


def _annex_points(uid: str, title: str, body: list[tuple[str, int]]) -> list[Unit]:
    starts, n = [], 1
    for i, (line, _) in enumerate(body):
        if line.startswith(f"{n}. "):
            starts.append(i)
            n += 1
    out = []
    for k, i in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(body)
        area = body[i][0].split(":")[0][3:].strip()
        out.append(Unit(f"{uid} {k + 1}", f"{title}: {area}", body[i][1], _join(body[i:end])))
    return out


def chunk(units: list[Unit], max_chars: int = 1400) -> list[Chunk]:
    """Split each unit into numbered paragraphs (Article 26(6)); long pieces into windows."""
    out: list[Chunk] = []
    for u in units:
        if u.id == "Annex III":  # its points are units of their own
            continue
        lines = u.text.split("\n")
        pieces: list[tuple[str, list[str]]] = []
        n = 1
        for line in lines:
            m = _PARA.match(line)
            if u.id.startswith("Article") and m and int(m.group(1)) == n:
                pieces.append((f"{u.id}({n})", [line]))
                n += 1
            elif pieces:
                pieces[-1][1].append(line)
            else:
                pieces.append((u.id, [line]))
        for cid, ls in pieces:
            for pid, text in _points(cid, ls):
                for start in range(0, max(len(text), 1), max_chars):
                    out.append(Chunk(pid, u.id, u.title, u.page, text[start : start + max_chars]))
    return out


def _points(cid: str, lines: list[str]) -> list[tuple[str, str]]:
    """Split a paragraph into its lettered points, '(a)', '(b)', ... in sequence; the lead-in goes with each."""
    starts, letter = [], "a"
    for i, line in enumerate(lines):
        if line.startswith(f"({letter}) "):
            starts.append(i)
            letter = chr(ord(letter) + 1)
    if len(starts) < 2:
        return [(cid, " ".join(lines))]
    lead = " ".join(lines[: starts[0]])[:300]
    out = []
    for k, i in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(lines)
        out.append((f"{cid}({chr(ord('a') + k)})", f"{lead} {' '.join(lines[i:end])}".strip()))
    return out


_ID = re.compile(
    r"^(?:(?P<art>art(?:icle)?\.?)\s*(?P<an>\d+)(?P<ap>(?:\s*\(\s*\w+\s*\))*)"
    r"|annex\s+(?P<ax>[ivxl]+)(?:[\s,]*(?:point\s*)?(?P<pt>\d+)\s*(?P<pp>(?:\(\s*\w+\s*\))*))?"
    r"|recital\s+(?P<rc>\d+))",
    re.I,
)


def normalise_id(ref: str) -> tuple[str, str] | None:
    """'Art. 26(6)' -> ('Article 26', '(6)'); 'Annex III, point 4(a)' -> ('Annex III 4', '(a)'); 'Recital 179'."""
    m = _ID.match(ref.strip())
    if not m:
        return None
    if m.group("an"):
        return f"Article {int(m.group('an'))}", re.sub(r"\s+", "", m.group("ap") or "")
    if m.group("ax"):
        unit = f"Annex {m.group('ax').upper()}" + (f" {m.group('pt')}" if m.group("pt") else "")
        return unit, re.sub(r"\s+", "", m.group("pp") or "")
    return f"Recital {int(m.group('rc'))}", ""


def _paragraph(text: str, n: int) -> str:
    lines = text.split("\n")
    start = next((i for i, line in enumerate(lines) if line.startswith(f"{n}. ")), None)
    if start is None:
        return ""
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith(f"{n + 1}. ")), len(lines))
    return " ".join(lines[start:end])


class Act:
    def __init__(self, units: list[Unit], chunks: list[Chunk] | None = None):
        self.units = {u.id: u for u in units}
        self.chunks = chunks if chunks is not None else chunk(units)
        self._docs = [tokenize(f"{c.title} {c.title} {c.text}") for c in self.chunks]
        self._df = Counter(t for d in self._docs for t in set(d))
        self._avg = sum(len(d) for d in self._docs) / max(len(self._docs), 1)

    # ------------------------------------------------------------- build / load
    @classmethod
    def from_pdf(cls, path: Path) -> Act:
        from pypdf import PdfReader

        return cls(parse([p.extract_text() or "" for p in PdfReader(str(path)).pages]))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"units": [asdict(u) for u in self.units.values()], "chunks": [asdict(c) for c in self.chunks]}
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> Act:
        if not Path(path).exists():
            raise FileNotFoundError(f"{path} not found: run `actagent build-index <path to the AI Act PDF>` first")
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([Unit(**u) for u in d["units"]], [Chunk(**c) for c in d["chunks"]])

    # ------------------------------------------------------------- search / read
    def search(self, query: str, k: int = 5, k1: float = 1.5, b: float = 0.75) -> list[tuple[Chunk, float]]:
        """Okapi BM25 over paragraph chunks; at most one hit per paragraph id."""
        q = tokenize(query)
        n = len(self._docs)
        scores = []
        for i, d in enumerate(self._docs):
            tf = Counter(d)
            s = 0.0
            for t in q:
                if t in tf:
                    idf = math.log(1 + (n - self._df[t] + 0.5) / (self._df[t] + 0.5))
                    s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * len(d) / self._avg))
            if s > 0:
                scores.append((s, i))
        scores.sort(reverse=True)
        out, seen = [], set()
        for s, i in scores:
            c = self.chunks[i]
            if c.id in seen:
                continue
            seen.add(c.id)
            out.append((c, round(s, 2)))
            if len(out) == k:
                break
        return out

    def read(self, ref: str, max_chars: int = 5000) -> Unit | None:
        """The text of a provision by its number. A paragraph reference returns that paragraph only."""
        key = normalise_id(ref)
        if key is None:
            return None
        uid, sub = key
        u = self.units.get(uid)
        if u is None:
            return None
        if sub:
            exact = [c for c in self.chunks if c.id == uid + sub]
            if exact:
                text = " ".join(dict.fromkeys(c.text for c in exact))
                return Unit(uid + sub, u.title, exact[0].page, text[:max_chars])
            para = re.fullmatch(r"\((\d+)\)", sub)
            if para:  # a paragraph that was split into lettered points: cut it from the unit text
                text = _paragraph(u.text, int(para.group(1)))
                pages = [c.page for c in self.chunks if c.id.startswith(uid + sub)]
                if text:
                    return Unit(uid + sub, u.title, pages[0] if pages else u.page, text[:max_chars])
        return Unit(u.id, u.title, u.page, u.text[:max_chars])
