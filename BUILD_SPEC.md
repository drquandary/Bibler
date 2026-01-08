# Citation-Grounded Claim Index Build Spec

## Goals
- Ingest trusted sources (pdf, html, markdown, text) with stable work ids.
- Extract citeable units with claims, support type, themes, keywords, and anchors.
- Provide retrieval that returns claims with exact citation pointers.
- Enforce page integrity for pdf sources.

## Non-Goals (MVP)
- Full citation-context learning from external corpora.
- Perfect sentence parsing or LLM-quality claim extraction.
- Production-grade UI.

## Stack
- Python 3.11+ (stdlib for sqlite and text processing).
- SQLite for storage.
- Optional: pymupdf for page-faithful pdf extraction; bs4 for html cleanup.

## Suggested Layout
- cindex.py (CLI + pipeline)
- data/ (sqlite db)
- sources/ (pdf, html, markdown, text)
- themes.json (optional controlled vocabulary)
- BUILD_SPEC.md (this doc)

## Data Model (SQLite)
- works: work_id, authors, year, title, venue, doi_isbn, bibtex_key, source_path, source_type, page_scheme
- pages: work_id, page_number, text, text_hash
- passages: passage_id, work_id, page_start, page_end, section_path, text
- claims: claim_id, passage_id, claim_text, support_type, confidence, anchor_quote, keywords_json, entities_json
- themes: theme_id, label, parent_theme_id
- claim_themes: claim_id, theme_id, weight
- citation_contexts: context_id, work_citing_id, cited_work_id, cited_pages, context_text, rhetorical_function
- embeddings: object_id, object_type, model, dims, vector_json
- search_candidates: sentence_text, section_path, provider, query_text, rank, title, authors, year, venue, doi, url, score, queried_at

## Offline Indexing Pipeline
1. Acquire: gather sources and minimal metadata.
2. Parse: extract per-page text (pdf) or per-loc text (non-pdf).
3. Segment: section -> paragraph -> sentence spans.
4. Annotate: extract claims + support type + keywords + anchors.
5. Embed: store a lightweight vector per claim (hash-bow in MVP).
6. Validate: store anchors and page hashes for later verification.
7. Persist: write to sqlite.

Optional:
- Online candidate search per sentence (OpenAlex/Crossref/Semantic Scholar).
- Store suggestions in `search_candidates`, then ingest PDFs for verification.

## During-Writing Retrieval
1. Classify intent (definition, evidence, method, etc).
2. Retrieve claims via semantic + keyword overlap.
3. Return top N claims with (Author Year Page) and passage preview.
4. Verify anchors when page_scheme == page.

## Page-Number Integrity
- Store per-page text for pdf sources.
- Verification checks that anchor phrases appear on the stored page text.
- If source is non-pdf, page_scheme is "loc" and results are flagged.

## themes.json (optional)
Example format:
{
  "themes": [
    {"label": "monumental faces", "keywords": ["mask", "face", "facade"]},
    {"label": "affect", "keywords": ["affect", "emotion", "awe"]}
  ]
}

## MVP CLI
- init-db: initialize sqlite schema
- ingest: parse and index a source
- query: retrieve candidate citations for draft text
- search-online: optional web search per sentence (suggestions only; no verification)
  - `--split-mode raw` scans raw text sentences (higher coverage for line-broken docs)
- rank-candidates: merge OpenAlex/Crossref outputs and pick the best candidates per sentence
- fetch-oa: download open-access PDFs for the top candidates and ingest them
  - Uses OpenAlex first, then Unpaywall by DOI when available
  - Optional: `--try-doi` attempts publisher PDF download via DOI (works only if IP access is allowed)

## Next Extensions
- Add citation-context ingestion (GROBID or parsed bibs).
- Add a real embedding model when available.
- Add a small UI (streamlit) for browsing passages and claims.
