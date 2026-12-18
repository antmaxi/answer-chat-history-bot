"""Rate-answer flow through the dispatcher."""

import asyncio
from collections import defaultdict, deque
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot
from aiogram.types import Update

from answerbot import answer, config, db, i18n, logconfig


def _buttons(markup):
    if markup is None:
        return []
    return [b for row in markup.inline_keyboard for b in row]


@pytest.fixture
def bot_module(monkeypatch):
    conn = db.connect(":memory:", check_same_thread=False)
    with monkeypatch.context() as setup:
        setup.setattr(db, "connect", lambda **kwargs: conn)
        setup.setattr(logconfig, "setup", lambda: None)
        from answerbot import bot

    monkeypatch.setattr(bot, "conn", conn)

    async def run_inline(func, *args, **kwargs):
        return func(*args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", run_inline)
    monkeypatch.setattr(bot, "_lang_for", AsyncMock(return_value="en"))
    monkeypatch.setattr(bot, "_history", defaultdict(deque))
    monkeypatch.setattr(bot, "_note_ask_latency", lambda seconds: None)
    monkeypatch.setattr(bot, "_answers", bot.cooldown.Cooldown(0))
    monkeypatch.setattr(bot, "_quota_block", lambda *args: None)
    monkeypatch.setattr(bot, "_embed", AsyncMock(return_value=None))
    monkeypatch.setattr(bot, "_spin_thinking", AsyncMock(return_value=None))
    monkeypatch.setattr(config, "TELEGRAM_CHAT_ID", -100123)
    yield bot
    conn.close()


def test_rate_button_on_abstain_answer(bot_module, monkeypatch):
    bot = bot_module
    monkeypatch.setattr(config, "QUERY_LOG", True)
    result = answer.Answer("Not found.", [])
    result.abstain = True
    monkeypatch.setattr(bot.retrieve, "search", lambda *args, **kwargs: [])
    monkeypatch.setattr(bot.answer, "complete_answer", lambda *args, **kwargs: result)
    monkeypatch.setattr(bot, "format_answer", lambda *args, **kwargs: result.text)
    thinking = SimpleNamespace(edit_text=AsyncMock(), reply=AsyncMock())
    message = SimpleNamespace(
        chat=SimpleNamespace(id=-100123),
        from_user=SimpleNamespace(id=12),
        reply_to_message=None,
        reply=AsyncMock(return_value=thinking),
    )

    async def run():
        await bot.respond(message, "Anything?", [-100123])
        markup = thinking.edit_text.await_args.kwargs["reply_markup"]
        labels = {b.text for b in _buttons(markup)}
        assert "Rate answer" in labels
        assert "Wrong source" not in labels

    asyncio.run(run())


def test_finalize_review_notifies_admin(bot_module, monkeypatch):
    bot = bot_module
    monkeypatch.setattr(config, "QUERY_LOG", True)
    monkeypatch.setattr(config, "ADMIN_USER_IDS", {99})
    notified: list[str] = []

    async def capture(bot_obj, text):
        notified.append(text)

    monkeypatch.setattr(bot, "_notify_admins", capture)
    qid = db.log_query(
        bot.conn,
        question="Q?",
        chat_ids=[-100123],
        window_ids=[1],
        cited_ids=[1],
        latency_ms=1,
        model="m",
        user_id=12,
        answer="Full answer.",
    )
    assert qid is not None
    telegram = Bot("123:token", session=AsyncMock())

    async def run():
        ok = await bot._finalize_review(
            telegram, 12, -100123, qid, 3, False, "helpful"
        )
        assert ok
        assert notified
        assert "3/5" in notified[0]
        assert "helpful" in notified[0]
        assert "Q?" not in notified[0]
        rows = db.list_reviews(bot.conn, limit=5)
        assert rows and int(rows[0]["include_qa"]) == 0

    asyncio.run(run())


def test_rate_unavailable_for_non_asker(bot_module, monkeypatch):
    bot = bot_module
    monkeypatch.setattr(config, "QUERY_LOG", True)
    hit = SimpleNamespace(log_id=lambda: 1)
    result = answer.Answer("A [W1].", [hit])
    monkeypatch.setattr(bot.retrieve, "search", lambda *args, **kwargs: [hit])
    monkeypatch.setattr(bot.answer, "complete_answer", lambda *args, **kwargs: result)
    monkeypatch.setattr(bot, "format_answer", lambda *args, **kwargs: result.text)
    thinking = SimpleNamespace(edit_text=AsyncMock(), reply=AsyncMock())
    message = SimpleNamespace(
        chat=SimpleNamespace(id=-100123),
        from_user=SimpleNamespace(id=12),
        reply_to_message=None,
        reply=AsyncMock(return_value=thinking),
    )
    session = AsyncMock()
    telegram = Bot("123:token", session=session)

    async def run():
        await bot.respond(message, "Q?", [-100123])
        update = Update.model_validate({
            "update_id": 2,
            "callback_query": {
                "id": "2",
                "from": {"id": 13, "is_bot": False, "first_name": "Other"},
                "chat_instance": "x",
                "message": {
                    "message_id": 50,
                    "date": 1700000000,
                    "chat": {"id": -100123, "type": "supergroup"},
                },
                "data": "rate:1",
            },
        })
        await bot.dp.feed_update(telegram, update)
        assert session.await_args.args[1].text == i18n.t("en", "rate_unavailable")

    asyncio.run(run())

