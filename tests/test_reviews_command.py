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
    monkeypatch.setattr(bot, "_cancel_pending_ask", lambda m: None)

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

