"""Admin /reviews delivery."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot
from aiogram.enums import ChatType
from aiogram.types import Message
from types import SimpleNamespace

from answerbot import config, db, i18n


@pytest.fixture
def bot_module(monkeypatch):
    conn = db.connect(":memory:", check_same_thread=False)
    with monkeypatch.context() as setup:
        setup.setattr(db, "connect", lambda **kwargs: conn)
        from answerbot import bot as bot_pkg
        from answerbot import logconfig

        setup.setattr(logconfig, "setup", lambda: None)
    monkeypatch.setattr(bot_pkg, "conn", conn)

    async def run_inline(func, *args, **kwargs):
        return func(*args, **kwargs)

    import asyncio as aio

    monkeypatch.setattr(aio, "to_thread", run_inline)
    monkeypatch.setattr(bot_pkg, "_lang_for", AsyncMock(return_value="en"))
    monkeypatch.setattr(config, "QUERY_LOG", True)
    monkeypatch.setattr(config, "ADMIN_USER_IDS", {99})
    monkeypatch.setattr(config, "TELEGRAM_CHAT_ID", -100123)
    bot_pkg._pending_review.clear()
    yield bot_pkg
    conn.close()


def test_reviews_in_group_dms_admin_not_group(bot_module, monkeypatch):
    bot = bot_module
    qid = db.log_query(
        bot.conn,
        question="secret?",
        chat_ids=[-100123],
        window_ids=[1],
        cited_ids=[],
        latency_ms=1,
        model="m",
        user_id=12,
        answer="secret answer",
    )
    assert qid is not None
    db.save_review(bot.conn, query_id=qid, user_id=12, rating=5, include_qa=True)
    dms: list[str] = []

    async def capture_dm(telegram, uid, text):
        dms.append(text)
        return True

    monkeypatch.setattr(bot, "_dm_admin", capture_dm)
    monkeypatch.setattr(bot, "_ensure_member", AsyncMock(return_value=True))
    monkeypatch.setattr(bot, "_cancel_pending_ask", AsyncMock())

    group_message = SimpleNamespace(
        chat=SimpleNamespace(id=-100123, type=ChatType.SUPERGROUP),
        from_user=SimpleNamespace(id=99),
        reply=AsyncMock(),
    )
    command = SimpleNamespace(args="")
    telegram = Bot("123:token", session=AsyncMock())

    async def run():
        await bot.cmd_reviews(group_message, command, telegram)

    asyncio.run(run())
    assert dms
    assert "secret?" in dms[0]
    group_message.reply.assert_awaited_once()
    ack = group_message.reply.await_args.args[0]
    assert ack == i18n.t("en", "reviews_sent_private")


def test_reviews_hide_source_the_admin_cannot_search(bot_module, monkeypatch):
    bot = bot_module
    monkeypatch.setattr(config, "SEARCH_CHAT_SCOPE", "all")
    monkeypatch.setattr(config, "SEARCH_CHAT_ACCESS", "members")
    monkeypatch.setattr(config, "TELEGRAM_CHAT_ID", -1001)
    monkeypatch.setattr(config, "TELEGRAM_CHAT_IDS", [-1001, -1002])
    monkeypatch.setattr(config, "ADMIN_USER_IDS", {99, 100})
    qid = db.log_query(
        bot.conn,
        question="secret?",
        chat_ids=[-1001, -1002],
        window_ids=[1],
        cited_ids=[],
        latency_ms=1,
        model="m",
        user_id=12,
        answer="SECRET",
    )
    assert qid is not None
    assert db.save_review(
        bot.conn,
        query_id=qid,
        user_id=12,
        rating=5,
        comment="note",
        include_qa=True,
        notify_admin_ids=[99, 100],
    )

    async def membership(telegram, uid, cid):
        return uid == 100 and cid == -1002

    monkeypatch.setattr(bot, "_user_in_chat", membership)
    sent: list[tuple[int, str]] = []

    async def capture_dm(telegram, uid, text):
        sent.append((uid, text))
        return True

    monkeypatch.setattr(bot, "_dm_admin", capture_dm)
    monkeypatch.setattr(bot, "_ensure_member", AsyncMock(return_value=True))
    monkeypatch.setattr(bot, "_cancel_pending_ask", AsyncMock())

    async def run():
        await bot._flush_review_notifications(SimpleNamespace())
        outsider = SimpleNamespace(
            chat=SimpleNamespace(id=-1001, type=ChatType.PRIVATE),
            from_user=SimpleNamespace(id=99),
            reply=AsyncMock(),
        )
        insider = SimpleNamespace(
            chat=SimpleNamespace(id=-1001, type=ChatType.PRIVATE),
            from_user=SimpleNamespace(id=100),
            reply=AsyncMock(),
        )
        command = SimpleNamespace(args="")
        telegram = Bot("123:token", session=AsyncMock())
        await bot.cmd_reviews(outsider, command, telegram)
        await bot.cmd_reviews(insider, command, telegram)
        return outsider, insider

    outsider, insider = asyncio.run(run())
    texts = {uid: text for uid, text in sent}
    assert "SECRET" not in texts[99]
    assert "not in" in texts[99]
    assert "note" in texts[99]
    assert "SECRET" in texts[100]
    outsider_text = outsider.reply.await_args.args[0]
    insider_text = insider.reply.await_args.args[0]
    assert "SECRET" not in outsider_text
    assert "not in" in outsider_text
    assert "SECRET" in insider_text



@pytest.mark.parametrize(
    ("user_id", "args", "reply_key"),
    [(12, None, "admins_only"), (99, "0", "reviews_usage")],
)
def test_reviews_rejects_request_before_reading_reviews(
    bot_module, monkeypatch, user_id, args, reply_key
):
    bot = bot_module
    monkeypatch.setattr(bot, "_ensure_member", AsyncMock(return_value=True))
    monkeypatch.setattr(bot, "_cancel_pending_ask", AsyncMock())
    read_db = AsyncMock()
    monkeypatch.setattr(bot, "_db", read_db)
    user_message = SimpleNamespace(
        chat=SimpleNamespace(id=user_id, type=ChatType.PRIVATE),
        from_user=SimpleNamespace(id=user_id),
        reply=AsyncMock(),
    )

    asyncio.run(bot.cmd_reviews(user_message, SimpleNamespace(args=args), SimpleNamespace()))

    user_message.reply.assert_awaited_once_with(i18n.t("en", reply_key))
    read_db.assert_not_awaited()


def test_reviews_group_dm_failure_does_not_expose_reviews(bot_module, monkeypatch):
    bot = bot_module
    qid = db.log_query(
        bot.conn,
        question="private question",
        chat_ids=[-100123],
        window_ids=[1],
        cited_ids=[],
        latency_ms=1,
        model="m",
        user_id=12,
        answer="private answer",
    )
    assert qid is not None
    assert db.save_review(bot.conn, query_id=qid, user_id=12, rating=0)
    monkeypatch.setattr(bot, "_ensure_member", AsyncMock(return_value=True))
    monkeypatch.setattr(bot, "_sources_visible_to", AsyncMock(return_value=True))
    dm = AsyncMock(return_value=False)
    monkeypatch.setattr(bot, "_dm_admin", dm)
    group_message = SimpleNamespace(
        chat=SimpleNamespace(id=-100123, type=ChatType.SUPERGROUP),
        from_user=SimpleNamespace(id=99),
        reply=AsyncMock(),
    )
    telegram = SimpleNamespace()

    asyncio.run(bot.cmd_reviews(group_message, SimpleNamespace(args=None), telegram))

    dm.assert_awaited_once()
    assert dm.await_args.args[:2] == (telegram, 99)
    assert "private answer" in dm.await_args.args[2]
    group_message.reply.assert_awaited_once_with(i18n.t("en", "reviews_dm_failed"))


def test_review_notification_retries_only_undelivered_current_admins(bot_module, monkeypatch):
    bot = bot_module
    qid = db.log_query(
        bot.conn,
        question="private question",
        chat_ids=[-100123],
        window_ids=[1],
        cited_ids=[],
        latency_ms=1,
        model="m",
        user_id=12,
        answer="private answer",
    )
    assert qid is not None
    assert db.save_review(
        bot.conn,
        query_id=qid,
        user_id=12,
        rating=5,
        comment="useful",
        include_qa=False,
        notify_admin_ids=[7, 99, 100],
    )
    monkeypatch.setattr(config, "ADMIN_USER_IDS", {99, 100})
    monkeypatch.setattr(bot, "_sources_visible_to", AsyncMock(return_value=True))
    dm = AsyncMock(side_effect=[False, True, True])
    monkeypatch.setattr(bot, "_dm_admin", dm)
    telegram = SimpleNamespace()

    async def run():
        await bot._flush_review_notifications(telegram)
        assert [row["admin_id"] for row in db.pending_review_notifications(bot.conn)] == [99]
        await bot._flush_review_notifications(telegram)
        assert db.pending_review_notifications(bot.conn) == []
        await bot._flush_review_notifications(telegram)

    asyncio.run(run())

    assert [call.args[1] for call in dm.await_args_list] == [99, 100, 99]
    for call in dm.await_args_list:
        text = call.args[2]
        assert "rating 5/5" in text and "useful" in text
        assert "private question" not in text and "private answer" not in text
