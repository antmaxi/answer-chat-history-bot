"""Answer ratings: admin DM formatting and /reviews listing."""

from __future__ import annotations

import json
import sqlite3

from answerbot import db, i18n
from answerbot.adminlog import MAX_LEN


def parse_reviews_limit(args: str | None) -> int:
    if args is None or not str(args).strip():
        return 20
    try:
        n = int(str(args).strip())
    except ValueError as exc:
        raise ValueError("limit must be an integer") from exc
    if n < 1:
        raise ValueError("limit must be positive")
    return min(n, 100)


def _trunc(text: str, limit: int) -> str:
    text = text or ""
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def wrong_source_eligible(row: sqlite3.Row | None) -> bool:
    if row is None:
        return False
    try:
        cited = json.loads(row["cited_ids"] or "[]")
    except json.JSONDecodeError:
        cited = []
    return bool(cited) and not int(row["abstain"] or 0)


def format_admin_dm(
    lang: str,
    *,
    query_id: int,
    user_id: int,
    question: str | None,
    answer: str | None,
    rating: int,
    comment: str | None,
    include_qa: bool,
) -> str:
    lines = [
        i18n.t(
            lang,
            "review_admin_dm_header",
            query_id=query_id,
            user_id=user_id,
            rating=rating,
        )
    ]
    if comment:
        lines.append(i18n.t(lang, "review_admin_dm_comment", comment=comment))
    if include_qa:
        lines.append(
            i18n.t(
                lang,
                "review_admin_dm_qa",
                question=_trunc(question or "", 1500),
                answer=_trunc(answer or "", 2000),
            )
        )
    else:
        lines.append(i18n.t(lang, "review_admin_dm_no_qa"))
    text = "\n\n".join(lines)
    if len(text) > MAX_LEN:
        return text[: MAX_LEN - 1] + "…"
    return text


def format_review_row(lang: str, row: sqlite3.Row) -> str:
    ts = db._iso_utc(int(row["ts"])) or str(row["ts"])
    flag = i18n.t(
        lang,
        "reviews_notify_full" if int(row["include_qa"]) else "reviews_notify_rating_only",
    )
    block = [
        i18n.t(
            lang,
            "reviews_row_header",
            review_id=row["review_id"],
            ts=ts,
            user_id=row["user_id"],
            rating=row["rating"],
            flag=flag,
        ),
        i18n.t(lang, "reviews_row_question", question=row["question"] or ""),
        i18n.t(lang, "reviews_row_answer", answer=row["answer"] or ""),
    ]
    comment = (row["comment"] or "").strip()
    if comment:
        block.append(i18n.t(lang, "reviews_row_comment", comment=comment))
    return "\n".join(block)


def format_reviews_list(lang: str, rows: list[sqlite3.Row], *, total: int) -> str:
    if not rows:
        return i18n.t(lang, "reviews_empty")
    parts = [i18n.t(lang, "reviews_header", shown=len(rows), total=total)]
    parts.extend(format_review_row(lang, row) for row in rows)
    return "\n\n".join(parts)

