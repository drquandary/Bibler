
#!/usr/bin/env python3
"""
Citation-grounded claim index MVP.

Usage:
  python cindex.py init-db --db data/citation_index.sqlite
  python cindex.py ingest --db data/citation_index.sqlite --source doc.md --source-type markdown
  python cindex.py query --db data/citation_index.sqlite --text "..." --top-n 5 --verify
  python cindex.py search-online --source doc.md --source-type markdown --provider openalex --max-sentences 10
  python cindex.py rank-candidates --inputs data/doc_web_candidates.jsonl data/doc_web_candidates_crossref.jsonl --output data/doc_web_candidates_ranked.jsonl
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
import re
import sqlite3
import sys
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "but",
    "by",
    "for",
    "from",
    "has",
    "have",
    "he",
    "her",
    "his",
    "if",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "to",
    "was",
    "were",
    "will",
    "with",
    "this",
    "these",
    "those",
}

SUPPORT_TYPE_KEYWORDS = {
    "definition": [
        "defined as",
        "refers to",
        "is defined",
        "means",
        "term",
    ],
    "empirical finding": [
        "data",
        "evidence",
        "findings",
        "observed",
        "measured",
        "experiment",
        "survey",
        "analysis shows",
    ],
    "interpretation": [
        "suggests",
        "indicates",
        "implies",
        "interprets",
        "signals",
    ],
    "historical fact": [
        "bc",
        "ad",
        "century",
        "dated",
        "period",
        "era",
    ],
    "critique": [
        "critique",
        "problem",
        "limitation",
        "however",
        "contra",
        "challenge",
    ],
    "theoretical claim": [
        "argues",
        "theory",
        "framework",
        "model",
        "proposes",
        "concept",
    ],
}

INTENT_TO_SUPPORT = {
    "definition/term usage": {"definition"},
    "evidence for factual claim": {"empirical finding", "historical fact"},
    "method justification": {"theoretical claim", "interpretation"},
    "theoretical alignment": {"theoretical claim"},
    "counterargument": {"critique"},
    "historiography/positioning": {"historical fact", "interpretation"},
    "background framing": {"historical fact", "interpretation"},
}

SKIP_SECTION_KEYWORDS = {"works cited", "bibliography", "references"}


@dataclass
class Page:
    number: int
    text: str


@dataclass
class Passage:
    text: str
    page_start: int
    page_end: int
    section_path: Optional[str]


@dataclass
class Claim:
    text: str
    support_type: str
    confidence: float
    anchor_quote: str
    keywords: List[str]
    entities: List[str]
    themes: List[Tuple[str, float]]


def init_db(db_path: str) -> None:
    db_dir = os.path.dirname(db_path)
    if db_dir:
        os.makedirs(db_dir, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS works (
            work_id TEXT PRIMARY KEY,
            source_path TEXT NOT NULL,
            source_type TEXT NOT NULL,
            page_scheme TEXT NOT NULL,
            authors TEXT,
            year INTEGER,
            title TEXT,
            venue TEXT,
            doi_isbn TEXT,
            bibtex_key TEXT,
            ingested_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS pages (
            page_id INTEGER PRIMARY KEY AUTOINCREMENT,
            work_id TEXT NOT NULL REFERENCES works(work_id),
            page_number INTEGER NOT NULL,
            text TEXT NOT NULL,
            text_hash TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS passages (
            passage_id INTEGER PRIMARY KEY AUTOINCREMENT,
            work_id TEXT NOT NULL REFERENCES works(work_id),
            page_start INTEGER,
            page_end INTEGER,
            section_path TEXT,
            text TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS claims (
            claim_id INTEGER PRIMARY KEY AUTOINCREMENT,
            passage_id INTEGER NOT NULL REFERENCES passages(passage_id),
            claim_text TEXT NOT NULL,
            support_type TEXT,
            confidence REAL,
            anchor_quote TEXT,
            keywords_json TEXT,
            entities_json TEXT
        );

        CREATE TABLE IF NOT EXISTS themes (
            theme_id INTEGER PRIMARY KEY AUTOINCREMENT,
            label TEXT NOT NULL UNIQUE,
            parent_theme_id INTEGER REFERENCES themes(theme_id)
        );

        CREATE TABLE IF NOT EXISTS claim_themes (
            claim_id INTEGER NOT NULL REFERENCES claims(claim_id),
            theme_id INTEGER NOT NULL REFERENCES themes(theme_id),
            weight REAL,
            PRIMARY KEY (claim_id, theme_id)
        );

        CREATE TABLE IF NOT EXISTS citation_contexts (
            context_id INTEGER PRIMARY KEY AUTOINCREMENT,
            work_citing_id TEXT REFERENCES works(work_id),
            cited_work_id TEXT REFERENCES works(work_id),
            cited_pages TEXT,
            context_text TEXT,
            rhetorical_function TEXT
        );

        CREATE TABLE IF NOT EXISTS embeddings (
            object_id INTEGER NOT NULL,
            object_type TEXT NOT NULL,
            model TEXT NOT NULL,
            dims INTEGER NOT NULL,
            vector_json TEXT NOT NULL,
            PRIMARY KEY (object_id, object_type, model)
        );

        CREATE TABLE IF NOT EXISTS search_candidates (
            candidate_id INTEGER PRIMARY KEY AUTOINCREMENT,
            sentence_text TEXT NOT NULL,
            section_path TEXT,
            provider TEXT NOT NULL,
            query_text TEXT NOT NULL,
            rank INTEGER NOT NULL,
            title TEXT,
            authors TEXT,
            year INTEGER,
            venue TEXT,
            doi TEXT,
            url TEXT,
            score REAL,
            queried_at TEXT NOT NULL
        );
        """
    )
    conn.commit()
    conn.close()


def normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def normalize_page_text(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = text.replace("\r", "\n")
    text = text.replace("-\n", "")
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def tokenize_words(text: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9']+", text)


def split_paragraphs(text: str) -> List[str]:
    text = normalize_page_text(text)
    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    return parts


def split_sentences(text: str) -> List[str]:
    text = normalize_text(text)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def detect_source_type(path: str, explicit: Optional[str]) -> str:
    if explicit:
        return explicit
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return "pdf"
    if ext in {".md", ".markdown"}:
        return "markdown"
    if ext in {".html", ".htm"}:
        return "html"
    return "text"


def compute_work_id(path: str, work_id: Optional[str], bibtex_key: Optional[str], doi_isbn: Optional[str]) -> str:
    if work_id:
        return work_id
    if bibtex_key:
        return bibtex_key
    if doi_isbn:
        return doi_isbn
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return f"sha256:{digest}"


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_pages_pdf(path: str) -> List[Page]:
    try:
        import fitz  # type: ignore
    except Exception as exc:  # pragma: no cover
        raise RuntimeError("pymupdf is required for pdf ingestion") from exc

    doc = fitz.open(path)
    pages: List[Page] = []
    for index, page in enumerate(doc):
        text = page.get_text("text")
        pages.append(Page(index + 1, normalize_page_text(text)))
    doc.close()
    return pages


def parse_markdown_paragraphs(text: str) -> List[Tuple[str, str]]:
    lines = text.splitlines()
    paragraphs: List[Tuple[str, str]] = []
    heading_stack: List[str] = []
    current_para: List[str] = []

    def flush_para() -> None:
        nonlocal current_para
        if current_para:
            para_text = " ".join([line.strip() for line in current_para]).strip()
            if para_text:
                section_path = " > ".join(heading_stack) if heading_stack else None
                paragraphs.append((section_path, para_text))
        current_para = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            flush_para()
            level = len(stripped.split(" ")[0])
            title = stripped[level:].strip()
            if title:
                heading_stack = heading_stack[: max(level - 1, 0)] + [title]
            continue
        if not stripped:
            flush_para()
            continue
        current_para.append(stripped)

    flush_para()
    return paragraphs


def build_virtual_pages(full_text: str, page_size_words: int) -> List[Page]:
    words = tokenize_words(full_text)
    pages: List[Page] = []
    if page_size_words <= 0:
        page_size_words = 350
    for i in range(0, len(words), page_size_words):
        page_num = (i // page_size_words) + 1
        page_text = " ".join(words[i : i + page_size_words])
        pages.append(Page(page_num, page_text))
    return pages

def extract_markdown(path: str, page_size_words: int) -> Tuple[List[Page], List[Passage], Optional[str]]:
    text = normalize_text(open(path, "r", encoding="utf-8").read())
    paragraphs = parse_markdown_paragraphs(text)
    pages = build_virtual_pages(text, page_size_words)

    passages: List[Passage] = []
    word_cursor = 0
    for section_path, para_text in paragraphs:
        words = tokenize_words(para_text)
        word_start = word_cursor
        word_end = word_cursor + len(words)
        word_cursor = word_end
        if not words:
            continue
        page_start = (word_start // page_size_words) + 1
        page_end = max(page_start, ((word_end - 1) // page_size_words) + 1)
        passages.append(Passage(para_text, page_start, page_end, section_path))

    title = None
    for line in text.splitlines():
        if line.startswith("# "):
            title = line[2:].strip()
            break
    return pages, passages, title


def extract_html(path: str, page_size_words: int) -> Tuple[List[Page], List[Passage]]:
    raw = open(path, "r", encoding="utf-8").read()
    try:
        from bs4 import BeautifulSoup  # type: ignore

        soup = BeautifulSoup(raw, "html.parser")
        text = normalize_text(soup.get_text("\n"))
    except Exception:
        text = normalize_text(re.sub(r"<[^>]+>", " ", raw))

    pages = build_virtual_pages(text, page_size_words)
    passages: List[Passage] = []
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    word_cursor = 0
    for para_text in paragraphs:
        words = tokenize_words(para_text)
        if not words:
            continue
        word_start = word_cursor
        word_end = word_cursor + len(words)
        word_cursor = word_end
        page_start = (word_start // page_size_words) + 1
        page_end = max(page_start, ((word_end - 1) // page_size_words) + 1)
        passages.append(Passage(para_text, page_start, page_end, None))
    return pages, passages


def extract_text(path: str, page_size_words: int) -> Tuple[List[Page], List[Passage]]:
    text = normalize_text(open(path, "r", encoding="utf-8").read())
    pages = build_virtual_pages(text, page_size_words)
    passages: List[Passage] = []
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    word_cursor = 0
    for para_text in paragraphs:
        words = tokenize_words(para_text)
        if not words:
            continue
        word_start = word_cursor
        word_end = word_cursor + len(words)
        word_cursor = word_end
        page_start = (word_start // page_size_words) + 1
        page_end = max(page_start, ((word_end - 1) // page_size_words) + 1)
        passages.append(Passage(para_text, page_start, page_end, None))
    return pages, passages


def extract_pages_and_passages(
    path: str, source_type: str, page_size_words: int
) -> Tuple[List[Page], List[Passage], Optional[str]]:
    if source_type == "pdf":
        pages = extract_pages_pdf(path)
        passages: List[Passage] = []
        for page in pages:
            for para in split_paragraphs(page.text):
                passages.append(Passage(para, page.number, page.number, None))
        return pages, passages, None
    if source_type == "markdown":
        pages, passages, title = extract_markdown(path, page_size_words)
        return pages, passages, title
    if source_type == "html":
        pages, passages = extract_html(path, page_size_words)
        return pages, passages, None
    pages, passages = extract_text(path, page_size_words)
    return pages, passages, None


def score_sentence(sentence: str) -> float:
    words = tokenize_words(sentence)
    if not words:
        return 0.0
    length = len(words)
    score = 0.5
    if 8 <= length <= 35:
        score += 0.2
    elif length < 6 or length > 45:
        score -= 0.2
    lower = sentence.lower()
    for key_list in SUPPORT_TYPE_KEYWORDS.values():
        for key in key_list:
            if key in lower:
                score += 0.2
                break
    if any(token.isdigit() for token in words):
        score += 0.05
    return max(0.0, min(score, 1.0))


def classify_support_type(sentence: str) -> str:
    lower = sentence.lower()
    for support_type, keys in SUPPORT_TYPE_KEYWORDS.items():
        for key in keys:
            if key in lower:
                return support_type
    return "interpretation"


def extract_keywords(text: str, top_n: int = 8) -> List[str]:
    tokens = [t.lower() for t in tokenize_words(text)]
    freq: Dict[str, int] = {}
    for token in tokens:
        if token in STOPWORDS or len(token) < 3:
            continue
        freq[token] = freq.get(token, 0) + 1
    sorted_items = sorted(freq.items(), key=lambda item: (-item[1], item[0]))
    return [token for token, _ in sorted_items[:top_n]]


def extract_entities(text: str, max_entities: int = 8) -> List[str]:
    candidates = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2}\b", text)
    cleaned = []
    for candidate in candidates:
        if candidate.lower() in STOPWORDS:
            continue
        cleaned.append(candidate)
    unique: List[str] = []
    for item in cleaned:
        if item not in unique:
            unique.append(item)
    return unique[:max_entities]


def extract_anchor_quote(sentence: str, word_count: int = 12) -> str:
    words = sentence.split()
    if len(words) <= word_count:
        return sentence
    return " ".join(words[:word_count])


def load_theme_vocab(path: str = "themes.json") -> List[Dict[str, object]]:
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    themes = data.get("themes", [])
    if not isinstance(themes, list):
        return []
    return themes


def tag_themes(text: str, theme_vocab: Sequence[Dict[str, object]]) -> List[Tuple[str, float]]:
    tags: List[Tuple[str, float]] = []
    lower = text.lower()
    for theme in theme_vocab:
        label = theme.get("label")
        keywords = theme.get("keywords", [])
        if not label or not keywords:
            continue
        matches = sum(1 for kw in keywords if kw.lower() in lower)
        if matches:
            weight = matches / max(len(keywords), 1)
            tags.append((str(label), float(weight)))
    return tags


def extract_claims_from_passage(
    passage: Passage, theme_vocab: Sequence[Dict[str, object]], max_claims: int
) -> List[Claim]:
    sentences = split_sentences(passage.text)
    scored = sorted(((score_sentence(s), s) for s in sentences), reverse=True)
    claims: List[Claim] = []
    for score, sentence in scored[: max_claims or 1]:
        support_type = classify_support_type(sentence)
        anchor_quote = extract_anchor_quote(sentence)
        keywords = extract_keywords(sentence)
        entities = extract_entities(sentence)
        themes = tag_themes(sentence, theme_vocab)
        claims.append(
            Claim(
                text=sentence,
                support_type=support_type,
                confidence=score,
                anchor_quote=anchor_quote,
                keywords=keywords,
                entities=entities,
                themes=themes,
            )
        )
    return claims


def hash_bow_vector(text: str, dims: int = 256) -> Tuple[str, List[float]]:
    tokens = [t.lower() for t in tokenize_words(text)]
    vec = [0.0] * dims
    for token in tokens:
        if token in STOPWORDS:
            continue
        h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16)
        idx = h % dims
        vec[idx] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    vec = [v / norm for v in vec]
    return f"hash-bow-v1-{dims}", vec


def should_skip_passage(section_path: Optional[str]) -> bool:
    if not section_path:
        return False
    lower = section_path.lower()
    return any(keyword in lower for keyword in SKIP_SECTION_KEYWORDS)


def strip_citations(text: str) -> str:
    text = re.sub(r"\([^)]*\)", "", text)
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def strip_markdown_formatting(text: str) -> str:
    text = re.sub(r"\[(.*?)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"[`*_]+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def load_source_text(path: str, source_type: str, page_size_words: int) -> str:
    if source_type == "pdf":
        pages = extract_pages_pdf(path)
        return "\n".join(page.text for page in pages)
    if source_type == "html":
        pages, _ = extract_html(path, page_size_words)
        return "\n".join(page.text for page in pages)
    return open(path, "r", encoding="utf-8").read()


def build_query(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    words = text.split()
    output: List[str] = []
    total = 0
    for word in words:
        extra = len(word) + (1 if output else 0)
        if total + extra > max_chars:
            break
        output.append(word)
        total += extra
    return " ".join(output)


def fetch_json(url: str, headers: Optional[Dict[str, str]] = None, timeout: int = 30) -> Dict[str, object]:
    request = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = response.read().decode("utf-8", errors="replace")
    return json.loads(data)


def parse_openalex_authors(item: Dict[str, object]) -> Optional[str]:
    authorships = item.get("authorships", []) if isinstance(item, dict) else []
    names: List[str] = []
    for author in authorships[:3]:
        author_obj = author.get("author", {}) if isinstance(author, dict) else {}
        name = author_obj.get("display_name")
        if name:
            names.append(name)
    return ", ".join(names) if names else None


def search_openalex(query: str, top_k: int, contact_email: Optional[str]) -> List[Dict[str, object]]:
    params = {"search": query, "per-page": top_k}
    if contact_email:
        params["mailto"] = contact_email
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    data = fetch_json(url, headers={"User-Agent": "cindex/0.1"})
    results = []
    for item in data.get("results", []):
        if not isinstance(item, dict):
            continue
        venue = None
        host = item.get("host_venue") or {}
        if isinstance(host, dict):
            venue = host.get("display_name")
        if not venue:
            primary = item.get("primary_location") or {}
            if isinstance(primary, dict):
                source = primary.get("source") or {}
                if isinstance(source, dict):
                    venue = source.get("display_name")
        result = {
            "title": item.get("display_name"),
            "authors": parse_openalex_authors(item),
            "year": item.get("publication_year"),
            "venue": venue,
            "doi": item.get("doi"),
            "url": (item.get("primary_location") or {}).get("landing_page_url") if isinstance(item.get("primary_location"), dict) else None,
            "score": item.get("relevance_score"),
        }
        if not result["url"]:
            result["url"] = item.get("id")
        results.append(result)
    return results


def fetch_openalex_work_by_doi(doi: str, contact_email: Optional[str]) -> Optional[Dict[str, object]]:
    doi = normalize_doi(doi)
    if not doi:
        return None
    doi_url = "https://doi.org/" + doi
    encoded = urllib.parse.quote(doi_url, safe="")
    url = "https://api.openalex.org/works/" + encoded
    if contact_email:
        url += "?" + urllib.parse.urlencode({"mailto": contact_email})
    try:
        return fetch_json(url, headers={"User-Agent": "cindex/0.1"})
    except Exception:  # pragma: no cover
        return None


def fetch_openalex_work_by_title(title: str, contact_email: Optional[str]) -> Optional[Dict[str, object]]:
    title = title.strip()
    if not title:
        return None
    params = {"search": title, "per-page": 1}
    if contact_email:
        params["mailto"] = contact_email
    url = "https://api.openalex.org/works?" + urllib.parse.urlencode(params)
    data = fetch_json(url, headers={"User-Agent": "cindex/0.1"})
    results = data.get("results", []) if isinstance(data, dict) else []
    if results:
        return results[0]
    return None


def extract_openalex_metadata(work: Dict[str, object]) -> Dict[str, Optional[object]]:
    if not work:
        return {}
    host = work.get("host_venue") or {}
    venue = host.get("display_name") if isinstance(host, dict) else None
    if not venue:
        primary = work.get("primary_location") or {}
        if isinstance(primary, dict):
            source = primary.get("source") or {}
            if isinstance(source, dict):
                venue = source.get("display_name")
    return {
        "title": work.get("display_name"),
        "authors": parse_openalex_authors(work),
        "year": work.get("publication_year"),
        "venue": venue,
        "doi": work.get("doi"),
        "url": (work.get("primary_location") or {}).get("landing_page_url")
        if isinstance(work.get("primary_location"), dict)
        else None,
        "open_access": work.get("open_access"),
        "best_oa_location": work.get("best_oa_location"),
    }


def extract_oa_urls(work: Dict[str, object]) -> Tuple[Optional[str], Optional[str]]:
    if not work:
        return None, None
    best = work.get("best_oa_location") or {}
    pdf_url = best.get("pdf_url") if isinstance(best, dict) else None
    landing_url = best.get("landing_page_url") if isinstance(best, dict) else None
    return pdf_url, landing_url


def safe_slug(text: str, fallback: str = "work", max_len: int = 80) -> str:
    if not text:
        return fallback
    text = normalize_title(text)
    if not text:
        return fallback
    text = text.replace(" ", "_")
    return text[:max_len]


def download_pdf(
    url: str, dest_path: str, timeout: int = 60, headers: Optional[Dict[str, str]] = None
) -> Tuple[bool, Optional[str]]:
    req_headers = {"User-Agent": "cindex/0.1"}
    if headers:
        req_headers.update(headers)
    request = urllib.request.Request(url, headers=req_headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "")
            if "pdf" not in content_type.lower() and not url.lower().endswith(".pdf"):
                return False, f"unexpected content type: {content_type}"
            data = response.read()
        with open(dest_path, "wb") as f:
            f.write(data)
        return True, None
    except Exception as exc:  # pragma: no cover
        return False, str(exc)


def download_pdf_via_doi(doi: str, dest_path: str, timeout: int = 60) -> Tuple[bool, Optional[str]]:
    doi = normalize_doi(doi)
    if not doi:
        return False, "missing doi"
    doi_url = "https://doi.org/" + doi
    return download_pdf(
        doi_url,
        dest_path,
        timeout=timeout,
        headers={"Accept": "application/pdf"},
    )


def ingest_pdf(
    db_path: str,
    source_path: str,
    work_id: str,
    title: Optional[str],
    authors: Optional[str],
    year: Optional[int],
    venue: Optional[str],
    doi: Optional[str],
    bibtex_key: Optional[str] = None,
) -> None:
    pages, passages, _ = extract_pages_and_passages(source_path, "pdf", 350)
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    store_work(
        conn,
        work_id=work_id,
        source_path=os.path.abspath(source_path),
        source_type="pdf",
        page_scheme="page",
        authors=authors,
        year=year,
        title=title,
        venue=venue,
        doi_isbn=doi,
        bibtex_key=bibtex_key,
    )
    store_pages(conn, work_id, pages)
    theme_vocab = load_theme_vocab("themes.json")
    store_passages_and_claims(conn, work_id, passages, theme_vocab, 2)
    conn.commit()
    conn.close()


def parse_crossref_authors(item: Dict[str, object]) -> Optional[str]:
    authors = item.get("author", []) if isinstance(item, dict) else []
    names: List[str] = []
    for author in authors[:3]:
        family = author.get("family")
        given = author.get("given")
        if family and given:
            names.append(f"{family}, {given}")
        elif family:
            names.append(family)
    return "; ".join(names) if names else None


def search_crossref(query: str, top_k: int) -> List[Dict[str, object]]:
    params = {"query.bibliographic": query, "rows": top_k}
    url = "https://api.crossref.org/works?" + urllib.parse.urlencode(params)
    data = fetch_json(url, headers={"User-Agent": "cindex/0.1"})
    message = data.get("message", {}) if isinstance(data, dict) else {}
    items = message.get("items", []) if isinstance(message, dict) else []
    results = []
    for item in items:
        if not isinstance(item, dict):
            continue
        container = item.get("container-title") or []
        venue = container[0] if isinstance(container, list) and container else None
        issued = item.get("issued", {})
        year = None
        if isinstance(issued, dict):
            date_parts = issued.get("date-parts") or []
            if isinstance(date_parts, list) and date_parts:
                year = date_parts[0][0]
        results.append(
            {
                "title": item.get("title", [None])[0] if isinstance(item.get("title"), list) else item.get("title"),
                "authors": parse_crossref_authors(item),
                "year": year,
                "venue": venue,
                "doi": item.get("DOI"),
                "url": item.get("URL"),
                "score": item.get("score"),
            }
        )
    return results


def resolve_doi_via_crossref(title: str) -> Optional[str]:
    if not title:
        return None
    results = search_crossref(title, 1)
    if not results:
        return None
    doi = results[0].get("doi")
    return normalize_doi(doi)


def fetch_unpaywall(doi: str, contact_email: Optional[str]) -> Optional[Dict[str, object]]:
    doi = normalize_doi(doi)
    if not doi:
        return None
    params = {"email": contact_email or ""}
    url = "https://api.unpaywall.org/v2/" + urllib.parse.quote(doi) + "?" + urllib.parse.urlencode(params)
    try:
        return fetch_json(url, headers={"User-Agent": "cindex/0.1"})
    except Exception:  # pragma: no cover
        return None


def extract_unpaywall_urls(record: Optional[Dict[str, object]]) -> Tuple[Optional[str], Optional[str]]:
    if not record:
        return None, None
    best = record.get("best_oa_location") or {}
    if isinstance(best, dict):
        pdf_url = best.get("url_for_pdf")
        landing_url = best.get("url")
        return pdf_url, landing_url
    return None, None


def search_semanticscholar(query: str, top_k: int, api_key: Optional[str]) -> List[Dict[str, object]]:
    params = {
        "query": query,
        "limit": top_k,
        "fields": "title,authors,year,venue,externalIds,url",
    }
    url = "https://api.semanticscholar.org/graph/v1/paper/search?" + urllib.parse.urlencode(params)
    headers = {"User-Agent": "cindex/0.1"}
    if api_key:
        headers["x-api-key"] = api_key
    data = fetch_json(url, headers=headers)
    results = []
    for item in data.get("data", []):
        if not isinstance(item, dict):
            continue
        authors = item.get("authors", [])
        author_names = ", ".join([a.get("name") for a in authors[:3] if a.get("name")])
        external = item.get("externalIds") or {}
        doi = external.get("DOI") if isinstance(external, dict) else None
        results.append(
            {
                "title": item.get("title"),
                "authors": author_names or None,
                "year": item.get("year"),
                "venue": item.get("venue"),
                "doi": doi,
                "url": item.get("url"),
                "score": None,
            }
        )
    return results


def search_provider(
    provider: str,
    query: str,
    top_k: int,
    api_key: Optional[str],
    contact_email: Optional[str],
) -> Tuple[List[Dict[str, object]], Optional[str]]:
    try:
        if provider == "openalex":
            return search_openalex(query, top_k, contact_email), None
        if provider == "crossref":
            return search_crossref(query, top_k), None
        if provider == "semanticscholar":
            return search_semanticscholar(query, top_k, api_key), None
    except Exception as exc:  # pragma: no cover
        return [], str(exc)
    return [], f"Unknown provider: {provider}"


def store_search_candidates(
    conn: sqlite3.Connection,
    sentence_text: str,
    section_path: Optional[str],
    provider: str,
    query_text: str,
    candidates: Sequence[Dict[str, object]],
) -> None:
    for rank, candidate in enumerate(candidates, start=1):
        conn.execute(
            """
            INSERT INTO search_candidates (
                sentence_text, section_path, provider, query_text, rank,
                title, authors, year, venue, doi, url, score, queried_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                sentence_text,
                section_path,
                provider,
                query_text,
                rank,
                candidate.get("title"),
                candidate.get("authors"),
                candidate.get("year"),
                candidate.get("venue"),
                candidate.get("doi"),
                candidate.get("url"),
                candidate.get("score"),
                dt.datetime.now(dt.UTC).isoformat(),
            ),
        )


def iter_sentence_candidates(
    passages: Sequence[Passage],
    min_words: int,
    keep_citations: bool,
) -> Iterable[Tuple[str, Optional[str]]]:
    for passage in passages:
        if should_skip_passage(passage.section_path):
            continue
        for sentence in split_sentences(passage.text):
            cleaned = sentence.strip()
            if not cleaned:
                continue
            cleaned = strip_markdown_formatting(cleaned)
            if not keep_citations:
                cleaned = strip_citations(cleaned)
            if len(tokenize_words(cleaned)) < min_words:
                continue
            yield cleaned, passage.section_path


def iter_sentence_candidates_raw(
    text: str,
    min_words: int,
    keep_citations: bool,
) -> Iterable[Tuple[str, Optional[str]]]:
    cleaned = strip_markdown_formatting(text)
    if not keep_citations:
        cleaned = strip_citations(cleaned)
    for sentence in split_sentences(cleaned):
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(tokenize_words(sentence)) < min_words:
            continue
        yield sentence, None


def normalize_doi(doi: Optional[str]) -> Optional[str]:
    if not doi:
        return None
    doi = doi.strip().lower()
    doi = doi.replace("https://doi.org/", "")
    doi = doi.replace("http://doi.org/", "")
    doi = doi.replace("doi:", "")
    return doi.strip() or None


def normalize_title(title: Optional[str]) -> str:
    if not title:
        return ""
    title = title.lower()
    title = re.sub(r"[^a-z0-9\s]", " ", title)
    title = re.sub(r"\s+", " ", title)
    return title.strip()


def tokenize_content(text: str) -> List[str]:
    tokens = [t.lower() for t in tokenize_words(text)]
    return [t for t in tokens if t not in STOPWORDS and len(t) > 2]


def candidate_key(candidate: Dict[str, object]) -> str:
    doi = normalize_doi(candidate.get("doi"))
    if doi:
        return f"doi:{doi}"
    title = normalize_title(candidate.get("title"))
    year = candidate.get("year") or ""
    return f"title:{title}|year:{year}"


def score_candidate(sentence: str, candidate: Dict[str, object]) -> float:
    title = candidate.get("title") or ""
    sentence_tokens = set(tokenize_content(sentence))
    title_tokens = set(tokenize_content(str(title)))
    overlap = len(sentence_tokens & title_tokens) / max(len(sentence_tokens), 1)
    provider_score = candidate.get("score") or 0.0
    doi_bonus = 0.4 if candidate.get("doi") else 0.0
    year_bonus = 0.1 if candidate.get("year") else 0.0
    return (overlap * 3.0) + doi_bonus + year_bonus + math.log1p(float(provider_score))


def merge_candidate_files(paths: Sequence[str]) -> Dict[Tuple[str, Optional[str]], List[Dict[str, object]]]:
    grouped: Dict[Tuple[str, Optional[str]], List[Dict[str, object]]] = {}
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                data = json.loads(line)
                sentence = data.get("sentence")
                section_path = data.get("section_path")
                if not sentence:
                    continue
                key = (sentence, section_path)
                grouped.setdefault(key, [])
                candidates = data.get("candidates") or []
                for candidate in candidates:
                    if not isinstance(candidate, dict):
                        continue
                    candidate = dict(candidate)
                    candidate["_provider"] = data.get("provider")
                    grouped[key].append(candidate)
    return grouped


def rank_candidates_for_sentence(
    sentence: str,
    candidates: Sequence[Dict[str, object]],
    top_k: int,
) -> List[Dict[str, object]]:
    best_by_key: Dict[str, Dict[str, object]] = {}
    for candidate in candidates:
        key = candidate_key(candidate)
        score = score_candidate(sentence, candidate)
        candidate = dict(candidate)
        candidate["combined_score"] = round(score, 4)
        existing = best_by_key.get(key)
        if not existing or candidate["combined_score"] > existing.get("combined_score", 0):
            best_by_key[key] = candidate
    ranked = sorted(best_by_key.values(), key=lambda item: item.get("combined_score", 0), reverse=True)
    if top_k > 0:
        return ranked[:top_k]
    return ranked

def store_work(
    conn: sqlite3.Connection,
    work_id: str,
    source_path: str,
    source_type: str,
    page_scheme: str,
    authors: Optional[str],
    year: Optional[int],
    title: Optional[str],
    venue: Optional[str],
    doi_isbn: Optional[str],
    bibtex_key: Optional[str],
) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO works (
            work_id, source_path, source_type, page_scheme,
            authors, year, title, venue, doi_isbn, bibtex_key, ingested_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            work_id,
            source_path,
            source_type,
            page_scheme,
            authors,
            year,
            title,
            venue,
            doi_isbn,
            bibtex_key,
            dt.datetime.now(dt.UTC).isoformat(),
        ),
    )


def store_pages(conn: sqlite3.Connection, work_id: str, pages: List[Page]) -> None:
    conn.execute("DELETE FROM pages WHERE work_id = ?", (work_id,))
    for page in pages:
        conn.execute(
            """
            INSERT INTO pages (work_id, page_number, text, text_hash)
            VALUES (?, ?, ?, ?)
            """,
            (work_id, page.number, page.text, hash_text(page.text)),
        )


def store_passages_and_claims(
    conn: sqlite3.Connection,
    work_id: str,
    passages: List[Passage],
    theme_vocab: Sequence[Dict[str, object]],
    max_claims_per_passage: int,
) -> None:
    conn.execute(
        "DELETE FROM claims WHERE passage_id IN (SELECT passage_id FROM passages WHERE work_id = ?)",
        (work_id,),
    )
    conn.execute("DELETE FROM passages WHERE work_id = ?", (work_id,))
    for passage in passages:
        cursor = conn.execute(
            """
            INSERT INTO passages (work_id, page_start, page_end, section_path, text)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                work_id,
                passage.page_start,
                passage.page_end,
                passage.section_path,
                passage.text,
            ),
        )
        passage_id = cursor.lastrowid
        if should_skip_passage(passage.section_path):
            continue
        claims = extract_claims_from_passage(passage, theme_vocab, max_claims_per_passage)
        for claim in claims:
            cursor = conn.execute(
                """
                INSERT INTO claims (
                    passage_id, claim_text, support_type, confidence,
                    anchor_quote, keywords_json, entities_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    passage_id,
                    claim.text,
                    claim.support_type,
                    claim.confidence,
                    claim.anchor_quote,
                    json.dumps(claim.keywords),
                    json.dumps(claim.entities),
                ),
            )
            claim_id = cursor.lastrowid
            for label, weight in claim.themes:
                theme_id = upsert_theme(conn, label)
                conn.execute(
                    """
                    INSERT OR REPLACE INTO claim_themes (claim_id, theme_id, weight)
                    VALUES (?, ?, ?)
                    """,
                    (claim_id, theme_id, weight),
                )
            model, vec = hash_bow_vector(claim.text)
            conn.execute(
                """
                INSERT OR REPLACE INTO embeddings (object_id, object_type, model, dims, vector_json)
                VALUES (?, 'claim', ?, ?, ?)
                """,
                (claim_id, model, len(vec), json.dumps(vec)),
            )


def upsert_theme(conn: sqlite3.Connection, label: str) -> int:
    cursor = conn.execute("SELECT theme_id FROM themes WHERE label = ?", (label,))
    row = cursor.fetchone()
    if row:
        return int(row[0])
    cursor = conn.execute("INSERT INTO themes (label) VALUES (?)", (label,))
    return int(cursor.lastrowid)


def classify_intent(text: str) -> str:
    lower = text.lower()
    if any(word in lower for word in ["define", "definition", "refers to", "means"]):
        return "definition/term usage"
    if any(word in lower for word in ["method", "approach", "we use", "we employ"]):
        return "method justification"
    if any(word in lower for word in ["however", "contra", "challenge", "critique"]):
        return "counterargument"
    if any(word in lower for word in ["background", "prior work", "literature", "history"]):
        return "background framing"
    if any(word in lower for word in ["review", "historiography", "positioning"]):
        return "historiography/positioning"
    if any(word in lower for word in ["evidence", "data", "findings", "shows"]):
        return "evidence for factual claim"
    if any(word in lower for word in ["theory", "framework", "argues", "suggests"]):
        return "theoretical alignment"
    return "background framing"


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    return sum(a * b for a, b in zip(vec_a, vec_b))


def load_claims(conn: sqlite3.Connection, model: str) -> List[Dict[str, object]]:
    rows = conn.execute(
        """
        SELECT c.claim_id, c.claim_text, c.support_type, c.confidence, c.anchor_quote,
               c.keywords_json, c.entities_json,
               p.passage_id, p.text, p.page_start, p.page_end, p.section_path,
               w.work_id, w.authors, w.year, w.title, w.source_path, w.page_scheme,
               e.vector_json, e.model
        FROM claims c
        JOIN passages p ON c.passage_id = p.passage_id
        JOIN works w ON p.work_id = w.work_id
        LEFT JOIN embeddings e ON e.object_id = c.claim_id AND e.object_type = 'claim' AND e.model = ?
        """,
        (model,),
    ).fetchall()
    claims = []
    for row in rows:
        claims.append(
            {
                "claim_id": row[0],
                "claim_text": row[1],
                "support_type": row[2],
                "confidence": row[3],
                "anchor_quote": row[4],
                "keywords": json.loads(row[5]) if row[5] else [],
                "entities": json.loads(row[6]) if row[6] else [],
                "passage_id": row[7],
                "passage_text": row[8],
                "page_start": row[9],
                "page_end": row[10],
                "section_path": row[11],
                "work_id": row[12],
                "authors": row[13],
                "year": row[14],
                "title": row[15],
                "source_path": row[16],
                "page_scheme": row[17],
                "vector": json.loads(row[18]) if row[18] else None,
                "model": row[19],
            }
        )
    return claims


def format_citation(authors: Optional[str], year: Optional[int], page_start: int, page_end: int) -> str:
    if authors:
        first = authors.split(",")[0].split(";")[0].strip()
    else:
        first = "Unknown"
    year_str = str(year) if year else "n.d."
    if page_start == page_end:
        pages = f"p. {page_start}"
    else:
        pages = f"pp. {page_start}-{page_end}"
    return f"{first} {year_str} {pages}"


def normalize_for_match(text: str) -> str:
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def verify_anchor(
    conn: sqlite3.Connection, work_id: str, page_start: int, page_end: int, anchor: str
) -> bool:
    pages = conn.execute(
        """
        SELECT page_number, text FROM pages
        WHERE work_id = ? AND page_number BETWEEN ? AND ?
        ORDER BY page_number
        """,
        (work_id, page_start, page_end),
    ).fetchall()
    if not pages:
        return False
    anchor_norm = normalize_for_match(anchor)
    for _, text in pages:
        if anchor_norm in normalize_for_match(text):
            return True
    return False


def query_claims(
    conn: sqlite3.Connection,
    query_text: str,
    top_n: int,
    verify_pages: bool,
) -> List[Dict[str, object]]:
    model, query_vec = hash_bow_vector(query_text)
    claims = load_claims(conn, model)
    query_keywords = set(extract_keywords(query_text))
    intent = classify_intent(query_text)
    intent_support = INTENT_TO_SUPPORT.get(intent, set())

    results = []
    for claim in claims:
        vec = claim.get("vector") or []
        semantic = cosine_similarity(query_vec, vec) if vec else 0.0
        claim_keywords = set(claim.get("keywords") or [])
        overlap = len(query_keywords & claim_keywords) / max(len(query_keywords), 1)
        support_match = 1.0 if claim.get("support_type") in intent_support else 0.0
        fit_score = (0.7 * semantic) + (0.2 * overlap) + (0.1 * support_match)
        citation = format_citation(
            claim.get("authors"), claim.get("year"), claim.get("page_start"), claim.get("page_end")
        )
        page_scheme = claim.get("page_scheme")
        page_verified = False
        page_note = None
        if verify_pages:
            if page_scheme != "page":
                page_note = "non-page source"
            else:
                page_verified = verify_anchor(
                    conn,
                    claim.get("work_id"),
                    int(claim.get("page_start")),
                    int(claim.get("page_end")),
                    claim.get("anchor_quote"),
                )
                if not page_verified:
                    page_note = "anchor not found on page"
        justification = build_justification(query_keywords, claim_keywords, claim.get("support_type"))
        results.append(
            {
                "claim_id": claim.get("claim_id"),
                "claim_text": claim.get("claim_text"),
                "support_type": claim.get("support_type"),
                "fit_score": round(fit_score, 3),
                "citation": citation,
                "page_verified": page_verified,
                "page_note": page_note,
                "passage_preview": shorten_text(claim.get("passage_text"), 280),
                "section_path": claim.get("section_path"),
                "work_id": claim.get("work_id"),
                "work_title": claim.get("title"),
                "justification": justification,
            }
        )

    results.sort(key=lambda item: item["fit_score"], reverse=True)
    return results[:top_n]


def build_justification(
    query_keywords: Iterable[str], claim_keywords: Iterable[str], support_type: Optional[str]
) -> str:
    overlap = sorted(set(query_keywords) & set(claim_keywords))
    overlap_text = ", ".join(overlap[:5]) if overlap else "semantic match"
    support = support_type or "interpretation"
    return f"Matches on {overlap_text}; support type {support}."


def shorten_text(text: Optional[str], length: int) -> str:
    if not text:
        return ""
    clean = " ".join(text.split())
    if len(clean) <= length:
        return clean
    return clean[: length - 3] + "..."

def ingest_command(args: argparse.Namespace) -> None:
    source_type = detect_source_type(args.source, args.source_type)
    work_id = compute_work_id(args.source, args.work_id, args.bibtex_key, args.doi_isbn)
    page_scheme = "page" if source_type == "pdf" else "loc"

    pages, passages, title_from_doc = extract_pages_and_passages(
        args.source, source_type, args.page_size_words
    )
    title = args.title or title_from_doc

    if args.max_passages:
        passages = passages[: args.max_passages]

    theme_vocab = load_theme_vocab(args.themes)

    conn = sqlite3.connect(args.db)
    conn.execute("PRAGMA foreign_keys = ON;")
    store_work(
        conn,
        work_id=work_id,
        source_path=os.path.abspath(args.source),
        source_type=source_type,
        page_scheme=page_scheme,
        authors=args.authors,
        year=args.year,
        title=title,
        venue=args.venue,
        doi_isbn=args.doi_isbn,
        bibtex_key=args.bibtex_key,
    )
    store_pages(conn, work_id, pages)
    store_passages_and_claims(conn, work_id, passages, theme_vocab, args.max_claims_per_passage)
    conn.commit()
    conn.close()

    print(f"Ingested {len(pages)} pages, {len(passages)} passages for work_id={work_id}")


def query_command(args: argparse.Namespace) -> None:
    if args.text_file:
        query_text = open(args.text_file, "r", encoding="utf-8").read()
    else:
        query_text = args.text or ""
    if not query_text.strip():
        raise SystemExit("Query text is required.")

    conn = sqlite3.connect(args.db)
    conn.execute("PRAGMA foreign_keys = ON;")
    results = query_claims(conn, query_text, args.top_n, args.verify)
    conn.close()

    if args.format == "json":
        print(json.dumps(results, indent=2))
        return

    for result in results:
        print(f"- {result['claim_text']}")
        print(f"  Citation: {result['citation']}")
        print(f"  Fit: {result['fit_score']} | Support: {result['support_type']}")
        if result["page_note"]:
            print(f"  Page note: {result['page_note']}")
        print(f"  Section: {result['section_path']}")
        print(f"  Justification: {result['justification']}")
        print(f"  Passage: {result['passage_preview']}")
        print()


def search_online_command(args: argparse.Namespace) -> None:
    source_type = detect_source_type(args.source, args.source_type)
    if args.split_mode == "raw":
        raw_text = load_source_text(args.source, source_type, args.page_size_words)
        sentence_iter = iter_sentence_candidates_raw(
            raw_text, args.min_words, args.keep_citations
        )
    else:
        pages, passages, _ = extract_pages_and_passages(
            args.source, source_type, args.page_size_words
        )
        sentence_iter = iter_sentence_candidates(
            passages, args.min_words, args.keep_citations
        )

    output = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
    conn = None
    if args.db:
        conn = sqlite3.connect(args.db)
        conn.execute("PRAGMA foreign_keys = ON;")

    results: List[Dict[str, object]] = []
    count = 0
    for sentence, section_path in sentence_iter:
        count += 1
        if args.max_sentences and count > args.max_sentences:
            break
        query_text = build_query(sentence, args.max_query_chars)
        candidates, error = search_provider(
            args.provider, query_text, args.top_k, args.api_key, args.contact_email
        )
        record = {
            "sentence": sentence,
            "section_path": section_path,
            "query": query_text,
            "provider": args.provider,
            "error": error,
            "candidates": candidates,
        }

        if conn and candidates:
            store_search_candidates(conn, sentence, section_path, args.provider, query_text, candidates)

        if args.format == "jsonl":
            output.write(json.dumps(record) + "\n")
        elif args.format == "text":
            output.write(f"- {sentence}\n")
            output.write(f"  Query: {query_text}\n")
            if error:
                output.write(f"  Error: {error}\n")
            for candidate in candidates[: args.top_k]:
                output.write(
                    f"  * {candidate.get('title')} ({candidate.get('year')})\n"
                )
            output.write("\n")
        else:
            results.append(record)

        if args.delay > 0:
            time.sleep(args.delay)

    if args.format == "json":
        output.write(json.dumps(results, indent=2))
        if output is not sys.stdout:
            output.write("\n")

    if conn:
        conn.commit()
        conn.close()
    if output is not sys.stdout:
        output.close()


def rank_candidates_command(args: argparse.Namespace) -> None:
    grouped = merge_candidate_files(args.inputs)
    output = open(args.output, "w", encoding="utf-8") if args.output else sys.stdout
    results: List[Dict[str, object]] = []

    for (sentence, section_path), candidates in grouped.items():
        ranked = rank_candidates_for_sentence(sentence, candidates, args.top_k)
        record = {
            "sentence": sentence,
            "section_path": section_path,
            "top_candidates": ranked,
        }
        if args.format == "jsonl":
            output.write(json.dumps(record) + "\n")
        else:
            results.append(record)

    if args.format == "json":
        output.write(json.dumps(results, indent=2))
        if output is not sys.stdout:
            output.write("\n")

    if output is not sys.stdout:
        output.close()


def fetch_oa_command(args: argparse.Namespace) -> None:
    if not os.path.exists(args.input):
        raise SystemExit(f"Input not found: {args.input}")
    os.makedirs(args.output_dir, exist_ok=True)
    if args.db and not os.path.exists(args.db):
        init_db(args.db)

    args.use_unpaywall = not args.no_unpaywall

    output = open(args.manifest, "w", encoding="utf-8") if args.manifest else sys.stdout
    count = 0

    with open(args.input, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            count += 1
            if args.top_n and count > args.top_n:
                break

            title = record.get("title")
            doi = record.get("doi")
            work = None
            source = None
            if doi:
                work = fetch_openalex_work_by_doi(doi, args.contact_email)
                source = "doi"
            if not work and title:
                work = fetch_openalex_work_by_title(title, args.contact_email)
                source = "title"

            meta = extract_openalex_metadata(work or {})
            pdf_url, landing_url = extract_oa_urls(work or {})

            resolved_doi = normalize_doi(meta.get("doi") or doi)
            if not resolved_doi and title:
                resolved_doi = resolve_doi_via_crossref(title)
            unpaywall_record = None
            unpaywall_pdf = None
            unpaywall_landing = None
            if args.use_unpaywall and resolved_doi:
                unpaywall_record = fetch_unpaywall(resolved_doi, args.contact_email)
                unpaywall_pdf, unpaywall_landing = extract_unpaywall_urls(unpaywall_record)

            filename_stub = safe_slug(meta.get("title") or title or "work")
            if doi:
                filename_stub = safe_slug(doi.replace("/", "_"), filename_stub)
            dest_path = os.path.join(args.output_dir, filename_stub + ".pdf")

            status = "skipped"
            error = None
            downloaded = False
            if not pdf_url and unpaywall_pdf:
                pdf_url = unpaywall_pdf
            if not landing_url and unpaywall_landing:
                landing_url = unpaywall_landing

            if pdf_url:
                if os.path.exists(dest_path):
                    status = "exists"
                    downloaded = True
                else:
                    downloaded, error = download_pdf(pdf_url, dest_path)
                    status = "downloaded" if downloaded else "failed"
            elif args.try_doi and resolved_doi:
                if os.path.exists(dest_path):
                    status = "exists"
                    downloaded = True
                else:
                    downloaded, error = download_pdf_via_doi(resolved_doi, dest_path)
                    status = "downloaded" if downloaded else "failed"
            else:
                status = "no_pdf_url"

            ingested = False
            work_id = resolved_doi or record.get("key") or filename_stub
            if args.ingest and downloaded and args.db:
                try:
                    ingest_pdf(
                        db_path=args.db,
                        source_path=dest_path,
                        work_id=str(work_id),
                        title=str(meta.get("title") or title) if (meta.get("title") or title) else None,
                        authors=meta.get("authors"),
                        year=meta.get("year"),
                        venue=meta.get("venue"),
                        doi=resolved_doi,
                    )
                    ingested = True
                except Exception as exc:  # pragma: no cover
                    error = str(exc)
                    status = "ingest_failed"

            out_record = {
                "input_title": title,
                "input_doi": doi,
                "match_source": source,
                "openalex_title": meta.get("title"),
                "openalex_doi": meta.get("doi"),
                "openalex_year": meta.get("year"),
                "openalex_authors": meta.get("authors"),
                "openalex_venue": meta.get("venue"),
                "resolved_doi": resolved_doi,
                "unpaywall_is_oa": (unpaywall_record or {}).get("is_oa") if isinstance(unpaywall_record, dict) else None,
                "unpaywall_oa_status": (unpaywall_record or {}).get("oa_status") if isinstance(unpaywall_record, dict) else None,
                "unpaywall_pdf_url": unpaywall_pdf,
                "unpaywall_landing_url": unpaywall_landing,
                "pdf_url": pdf_url,
                "landing_url": landing_url,
                "file_path": dest_path if downloaded else None,
                "status": status,
                "ingested": ingested,
                "error": error,
            }
            output.write(json.dumps(out_record) + "\n")

            if args.delay > 0:
                time.sleep(args.delay)

    if output is not sys.stdout:
        output.close()


def init_command(args: argparse.Namespace) -> None:
    init_db(args.db)
    print(f"Initialized database at {args.db}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Citation-grounded claim index MVP")
    subparsers = parser.add_subparsers(dest="command", required=True)

    init_parser = subparsers.add_parser("init-db", help="Initialize the SQLite database")
    init_parser.add_argument("--db", required=True, help="Path to SQLite DB")
    init_parser.set_defaults(func=init_command)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest a source into the index")
    ingest_parser.add_argument("--db", required=True, help="Path to SQLite DB")
    ingest_parser.add_argument("--source", required=True, help="Path to source file")
    ingest_parser.add_argument(
        "--source-type",
        choices=["pdf", "markdown", "html", "text"],
        help="Override source type detection",
    )
    ingest_parser.add_argument("--work-id", help="Stable work id (bibtex key or DOI preferred)")
    ingest_parser.add_argument("--authors", help="Author string, e.g. Last, First; Next, First")
    ingest_parser.add_argument("--year", type=int, help="Publication year")
    ingest_parser.add_argument("--title", help="Work title")
    ingest_parser.add_argument("--venue", help="Venue or journal")
    ingest_parser.add_argument("--doi-isbn", help="DOI or ISBN")
    ingest_parser.add_argument("--bibtex-key", help="BibTeX key")
    ingest_parser.add_argument("--page-size-words", type=int, default=350)
    ingest_parser.add_argument("--max-claims-per-passage", type=int, default=2)
    ingest_parser.add_argument("--max-passages", type=int, default=0)
    ingest_parser.add_argument(
        "--themes", default="themes.json", help="Path to themes.json (optional)"
    )
    ingest_parser.set_defaults(func=ingest_command)

    query_parser = subparsers.add_parser("query", help="Retrieve candidate citations")
    query_parser.add_argument("--db", required=True, help="Path to SQLite DB")
    query_parser.add_argument("--text", help="Query text")
    query_parser.add_argument("--text-file", help="Path to file with query text")
    query_parser.add_argument("--top-n", type=int, default=5)
    query_parser.add_argument("--verify", action="store_true", help="Verify page anchors")
    query_parser.add_argument("--format", choices=["json", "text"], default="json")
    query_parser.set_defaults(func=query_command)

    search_parser = subparsers.add_parser(
        "search-online", help="Search online for candidate sources per sentence"
    )
    search_parser.add_argument("--source", required=True, help="Path to source file")
    search_parser.add_argument(
        "--source-type",
        choices=["pdf", "markdown", "html", "text"],
        help="Override source type detection",
    )
    search_parser.add_argument("--db", help="Path to SQLite DB (optional)")
    search_parser.add_argument(
        "--provider",
        choices=["openalex", "crossref", "semanticscholar"],
        default="openalex",
    )
    search_parser.add_argument("--top-k", type=int, default=3)
    search_parser.add_argument("--max-sentences", type=int, default=0)
    search_parser.add_argument("--min-words", type=int, default=6)
    search_parser.add_argument("--delay", type=float, default=1.0)
    search_parser.add_argument("--max-query-chars", type=int, default=180)
    search_parser.add_argument("--keep-citations", action="store_true")
    search_parser.add_argument(
        "--split-mode",
        choices=["paragraph", "raw"],
        default="paragraph",
        help="Use paragraph-based segmentation or raw sentence splitting",
    )
    search_parser.add_argument("--api-key", help="API key for Semantic Scholar (optional)")
    search_parser.add_argument("--contact-email", help="Contact email for OpenAlex mailto (optional)")
    search_parser.add_argument("--format", choices=["json", "jsonl", "text"], default="jsonl")
    search_parser.add_argument("--output", help="Write results to a file instead of stdout")
    search_parser.add_argument("--page-size-words", type=int, default=350)
    search_parser.set_defaults(func=search_online_command)

    rank_parser = subparsers.add_parser(
        "rank-candidates", help="Merge and rank candidate sources from JSONL files"
    )
    rank_parser.add_argument(
        "--inputs", nargs="+", required=True, help="JSONL candidate files"
    )
    rank_parser.add_argument("--output", required=True, help="Path to ranked JSONL/JSON")
    rank_parser.add_argument("--top-k", type=int, default=5)
    rank_parser.add_argument("--format", choices=["jsonl", "json"], default="jsonl")
    rank_parser.set_defaults(func=rank_candidates_command)

    fetch_parser = subparsers.add_parser(
        "fetch-oa", help="Download open-access PDFs for top candidates"
    )
    fetch_parser.add_argument("--input", required=True, help="Candidate priority JSONL")
    fetch_parser.add_argument("--top-n", type=int, default=20)
    fetch_parser.add_argument("--output-dir", default="sources/oa")
    fetch_parser.add_argument("--manifest", default="data/doc_oa_fetch.jsonl")
    fetch_parser.add_argument("--db", help="SQLite DB path (optional, for ingest)")
    fetch_parser.add_argument("--ingest", action="store_true", help="Ingest downloaded PDFs")
    fetch_parser.add_argument("--delay", type=float, default=1.0)
    fetch_parser.add_argument("--contact-email", help="Contact email for OpenAlex (optional)")
    fetch_parser.add_argument(
        "--no-unpaywall", action="store_true", help="Disable Unpaywall OA lookup"
    )
    fetch_parser.add_argument(
        "--try-doi", action="store_true", help="Try DOI PDF download via content negotiation"
    )
    fetch_parser.set_defaults(func=fetch_oa_command)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
