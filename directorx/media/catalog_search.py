from __future__ import annotations

import math
from typing import Any

from .metadata import _tokens
from .models import MediaSearchHit


def search_catalog(
    library: Any,
    query: str,
    *,
    kind: str | None = None,
    tag: str | None = None,
    status: str | None = None,
    limit: int = 48,
    page: int = 1,
) -> dict[str, Any]:
    """Paged search in the SQLite FTS index; never deep-scans collection dirs.

    ``MediaLibrary.search`` remains the compatibility API for small sets. This
    workbench query ranks all FTS matches, filters inside SQL and materializes
    a temporary score table, then reads just the rows for the requested page.
    """
    page = max(1, int(page))
    limit = max(1, min(80, int(limit)))
    if kind not in {None, "video", "audio", "image"}:
        raise ValueError("Unknown media kind")
    if status not in {None, "available", "offline"}:
        raise ValueError("Unknown media status")
    if len(query) > 300:
        raise ValueError("Search query must be at most 300 characters")
    terms = sorted(_tokens(query))
    if not terms:
        return {
            "hits": [],
            "total": 0,
            "page": page,
            "page_size": limit,
            "pages": 0,
            "has_more": False,
        }
    # Every token must occur in an indexed text field. OR widened multi-word
    # queries to unrelated rows even when the other word occurred nowhere.
    expression = " AND ".join('"' + token.replace('"', '""') + '"' for token in terms)
    filters: list[str] = []
    params: list[object] = []
    for col, val in (("a.kind", kind), ("a.status", status)):
        if val:
            filters.append(f"{col}=?")
            params.append(val)
    if tag:
        filters.append(
            "EXISTS (SELECT 1 FROM json_each(a.tags_json) WHERE value=? COLLATE NOCASE)"
        )
        params.append(tag)
    # Visible evidence condition ranks before page/limit. Plain multi-word
    # queries require the literal phrase; tag/note tokens are normalized as an
    # exact set, so `only-first` still finds that label without treating two
    # unrelated word matches elsewhere as a successful search.
    evidence: list[str] = []
    evidence_params: list[object] = []
    for col in ("f.title", "f.tags", "f.notes", "f.transcript", "f.extra"):
        evidence.append(
            "(" + " AND ".join(f"instr(lower({col}), ?) > 0" for _ in terms) + ")"
        )
        evidence_params.extend(terms)
    tag_clause = " AND ".join("instr(lower(a.tags_json), ?) > 0" for _ in terms)
    note_clause = " AND ".join("instr(lower(a.notes_json), ?) > 0" for _ in terms)
    evidence_sql = (
        "(" + " OR ".join(evidence) + f") OR ({tag_clause}) OR ({note_clause})"
    )
    evidence_params.extend([term for term in terms] + [term for term in terms])
    filter_sql = "".join(" AND " + item for item in filters)
    with library._connect() as db:
        db.execute("DROP TABLE IF EXISTS temp.search_ranked")
        # bm25 uses one weight per FTS column, including the UNINDEXED id;
        # lower is more relevant, so negate it to sort across relevant rows.
        db.execute(
            "CREATE TEMP TABLE search_ranked(id TEXT PRIMARY KEY, "
            "term_score INTEGER NOT NULL, title_hit INTEGER NOT NULL, "
            "tag_hit INTEGER NOT NULL, note_hit INTEGER NOT NULL, "
            "path_hit INTEGER NOT NULL, video_first INTEGER NOT NULL, "
            "fts_rank REAL NOT NULL)",
            [],
        )
        db.execute(
            "INSERT INTO temp.search_ranked "
            "SELECT a.id, (SELECT COUNT(*) FROM json_each(?) t WHERE "
            "instr(lower(f.title),t.value)>0 OR instr(lower(f.tags),t.value)>0 "
            "OR instr(lower(f.notes),t.value)>0 "
            "OR instr(lower(f.transcript),t.value)>0 "
            "OR instr(lower(f.extra),t.value)>0), "
            "CASE WHEN instr(lower(f.title),?)>0 THEN 1 ELSE 0 END, "
            "CASE WHEN instr(lower(f.tags),?)>0 THEN 1 ELSE 0 END, "
            "CASE WHEN instr(lower(f.notes),?)>0 THEN 1 ELSE 0 END, "
            "CASE WHEN instr(lower(a.path),?)>0 THEN 1 ELSE 0 END, "
            "CASE WHEN a.kind='video' THEN 0 ELSE 1 END, "
            "bm25(assets_fts) + (instr(lower(f.notes),?)*0.16) "
            "+ (instr(lower(f.tags),?)>0)*0.22 + (instr(lower(f.title),?)>0)*0.17 "
            "FROM assets_fts f JOIN assets a ON a.id=f.id "
            "WHERE assets_fts MATCH ? AND (" + evidence_sql + ")" + filter_sql,
            [
                __import__("json").dumps(terms, ensure_ascii=False),
                *([query.strip()] * 7),
                expression,
                *evidence_params,
                *params,
            ],
        )
        total = db.execute("SELECT COUNT(*) FROM temp.search_ranked").fetchone()[0]
        pages = math.ceil(total / limit) if total else 0
        rows = db.execute(
            "SELECT a.*, r.* FROM temp.search_ranked r JOIN assets a ON a.id=r.id "
            "ORDER BY r.fts_rank, r.video_first, a.id LIMIT ? OFFSET ?",
            (limit, (page - 1) * limit),
        ).fetchall()
    hits: list[MediaSearchHit] = []
    for row in rows:
        evidence = ["fts"]
        if row["tag_hit"]:
            evidence.append("tag")
        if row["title_hit"]:
            evidence.append("title")
        if row["path_hit"]:
            evidence.append("keyword")
        if row["note_hit"]:
            evidence.append("note")
        hits.append(
            MediaSearchHit(
                asset=library._row_to_asset(row),
                score=round(min(1.0, max(0.0, 1.0 - row["fts_rank"] / 12.0)), 4),
                matched_by=sorted(set(evidence)),
                matched_terms=terms[:24],
            )
        )
    return {
        "hits": hits,
        "total": total,
        "page": page,
        "page_size": limit,
        "pages": pages,
        "has_more": page < pages,
    }


def query_terms(query: str) -> list[str]:
    """Public query normalization matching transcript FTS tokens."""
    return sorted(_tokens(query))


def search_cues(
    library: Any,
    query: str,
    *,
    asset_ids: list[str] | None = None,
    limit: int = 50,
    page: int = 1,
) -> dict[str, Any]:
    """Find exact phrase or all-term matches inside indexed subtitle cues.

    Scoped to the already filtered asset-level pages from ``search_catalog``,
    so a cue hit can never escape the active folder/type/status filters. We use
    literal substring matching on the cue text and its token set on short path
    matches; no cue is returned for a partial multi-word phrase.
    """
    terms = query_terms(query)
    normalized = query.strip().casefold()
    page = max(1, int(page))
    limit = max(1, min(100, int(limit)))
    if not terms or not asset_ids:
        return {
            "hits": [],
            "total": 0,
            "page": page,
            "page_size": limit,
            "pages": 0,
            "has_more": False,
        }
    marks = ",".join("?" for _ in asset_ids)
    with library._connect() as db:
        rows = db.execute(
            "SELECT c.asset_id,c.source,c.start_s,c.end_s,c.text,c.ordinal,a.title "
            "FROM subtitle_cues c JOIN assets a ON a.id=c.asset_id "
            f"WHERE c.asset_id IN ({marks}) "
            "ORDER BY c.asset_id,c.start_s,c.ordinal,c.source",
            asset_ids,
        ).fetchall()
    matches = []
    for row in rows:
        text = (row["text"] or "").strip()
        folded = text.casefold()
        if not text:
            continue
        words = _tokens(text)
        phrase = normalized in folded
        # English tokens exclude trailing punctuation; CJK tokens use bigrams.
        # Match the query words with same normalization, inside this one cue.
        strict = all(term in words for term in terms)
        if not phrase and not strict:
            continue
        matches.append(
            {
                "asset_id": row["asset_id"],
                "title": row["title"],
                "start_s": row["start_s"],
                "end_s": row["end_s"],
                "text": text,
                "source": row["source"],
                "exact_phrase": phrase,
                "matched_terms": terms,
            }
        )
    # Phrase matches first; then shorter, earlier captions. Stable across pages.
    matches.sort(
        key=lambda item: (
            not item["exact_phrase"],
            item["end_s"] - item["start_s"],
            item["start_s"],
            item["asset_id"],
            item["source"],
        )
    )
    total = len(matches)
    pages = math.ceil(total / limit) if total else 0
    return {
        "hits": matches[(page - 1) * limit : page * limit],
        "total": total,
        "page": page,
        "page_size": limit,
        "pages": pages,
        "has_more": page < pages,
    }
