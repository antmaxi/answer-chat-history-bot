"""answer_reviews table and formatters."""

import pytest

from answerbot import config, db, reviews


def test_save_review_asker_only_and_upsert(monkeypatch):
    monkeypatch.setattr(config, "QUERY_LOG", True)
    conn = db.connect(":memory:")
    try:
        qid = db.log_query(
            conn,
            question="What?",
            chat_ids=[-1],
            window_ids=[1],
            cited_ids=[1],
            latency_ms=10,
            model="test",
            user_id=42,
            answer="Because.",
        )
        assert qid is not None
        assert db.save_review(
            conn, query_id=qid, user_id=42, rating=4, comment="ok", include_qa=True
        )
        assert not db.save_review(
            conn, query_id=qid, user_id=99, rating=1, comment="nope"
        )
        assert db.save_review(
            conn, query_id=qid, user_id=42, rating=2, comment=None, include_qa=False
        )
        rows = db.list_reviews(conn, limit=10)
        assert len(rows) == 1
        assert int(rows[0]["rating"]) == 2
        assert int(rows[0]["include_qa"]) == 0
        assert rows[0]["question"] == "What?"
    finally:
        conn.close()


def test_list_reviews_order(monkeypatch):
    monkeypatch.setattr(config, "QUERY_LOG", True)
    conn = db.connect(":memory:")
    try:
        for n, rating in enumerate((3, 5)):
            qid = db.log_query(
                conn,
                question=f"Q{n}",
                chat_ids=None,
                window_ids=[n],
                cited_ids=[],
                latency_ms=1,
                model="m",
                user_id=1,
                answer=f"A{n}",
            )
            assert qid is not None
            db.save_review(conn, query_id=qid, user_id=1, rating=rating)
        rows = db.list_reviews(conn, limit=10)
        assert [int(r["rating"]) for r in rows] == [5, 3]
    finally:
        conn.close()


def test_format_admin_dm_include_qa():
    full = reviews.format_admin_dm(
        "en",
        query_id=7,
        user_id=3,
        question="Q",
        answer="A",
        rating=4,
        comment="nice",
        include_qa=True,
    )
    assert "Q: Q" in full and "A: A" in full and "nice" in full
    slim = reviews.format_admin_dm(
        "en",
        query_id=7,
        user_id=3,
        question="Q",
        answer="A",
        rating=4,
        comment="nice",
        include_qa=False,
    )
    assert "Q: Q" not in slim and "A: A" not in slim
    assert "nice" in slim


def test_parse_reviews_limit():
    assert reviews.parse_reviews_limit(None) == 20
    assert reviews.parse_reviews_limit("5") == 5
    with pytest.raises(ValueError):
        reviews.parse_reviews_limit("nope")


def test_format_admin_dm_hides_restricted_source():
    hidden = reviews.format_admin_dm(
        "en",
        query_id=7,
        user_id=3,
        question="SecretQ",
        answer="SecretA",
        rating=4,
        comment="nice",
        include_qa=True,
        hide_source=True,
    )
    assert "SecretQ" not in hidden
    assert "SecretA" not in hidden
    assert "nice" in hidden
    assert "not in" in hidden


def test_notification_queue_skips_identical_resend(monkeypatch):
    monkeypatch.setattr(config, "QUERY_LOG", True)
    conn = db.connect(":memory:")
    try:
        qid = db.log_query(
            conn,
            question="What?",
            chat_ids=[-1],
            window_ids=[1],
            cited_ids=[1],
            latency_ms=10,
            model="test",
            user_id=42,
            answer="Because.",
        )
        assert qid is not None
        assert db.save_review(
            conn,
            query_id=qid,
            user_id=42,
            rating=4,
            comment="ok",
            include_qa=True,
            notify_admin_ids=[7],
        )
        pending = db.pending_review_notifications(conn)
        assert len(pending) == 1
        assert pending[0]["answer"] == "Because."
        db.mark_review_notification_sent(conn, int(pending[0]["id"]))
        assert db.save_review(
            conn,
            query_id=qid,
            user_id=42,
            rating=4,
            comment="ok",
            include_qa=True,
            notify_admin_ids=[7],
        )
        assert db.pending_review_notifications(conn) == []
        assert db.save_review(
            conn,
            query_id=qid,
            user_id=42,
            rating=1,
            comment="ok",
            include_qa=True,
            notify_admin_ids=[7],
        )
        resent = db.pending_review_notifications(conn)
        assert len(resent) == 1
        assert int(resent[0]["rating"]) == 1
    finally:
        conn.close()


def test_try_mark_review_notification_is_conditional(monkeypatch):
    monkeypatch.setattr(config, "QUERY_LOG", True)
    conn = db.connect(":memory:")
    try:
        qid = db.log_query(
            conn,
            question="Q",
            chat_ids=[-1],
            window_ids=[1],
            cited_ids=[],
            latency_ms=1,
            model="m",
            user_id=1,
            answer="A",
        )
        assert qid is not None
        db.save_review(
            conn, query_id=qid, user_id=1, rating=2, include_qa=True, notify_admin_ids=[9]
        )
        pending = db.pending_review_notifications(conn)
        note = pending[0]
        assert db.review_notification_matches_review(note)
        assert db.try_mark_review_notification_sent(
            conn,
            note_id=int(note["id"]),
            review_id=int(note["review_id"]),
            admin_id=int(note["admin_id"]),
            fingerprint=note["fingerprint"],
            review_ts=int(note["review_ts"]),
        )
        assert not db.try_mark_review_notification_sent(
            conn,
            note_id=int(note["id"]),
            review_id=int(note["review_id"]),
            admin_id=int(note["admin_id"]),
            fingerprint=note["fingerprint"],
            review_ts=int(note["review_ts"]),
        )
    finally:
        conn.close()

