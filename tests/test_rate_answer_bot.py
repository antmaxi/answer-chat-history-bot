"""Rate-answer flow through the dispatcher."""

import asyncio
import time
from collections import defaultdict, deque
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from aiogram import Bot
from aiogram.methods import EditMessageReplyMarkup, SendMessage
from aiogram.types import Message, Update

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
    bot._pending_review.clear()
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

    async def capture(bot_obj, uid, text):
        notified.append(text)
        return True

    monkeypatch.setattr(bot, "_dm_admin", capture)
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


def _review_callback(data: str, message_id: int, user_id: int = 12) -> dict:
    return {
        "id": data,
        "from": {"id": user_id, "is_bot": False, "first_name": "A"},
        "chat_instance": "x",
        "message": {
            "message_id": message_id,
            "date": 1700000000,
            "chat": {"id": -100123, "type": "supergroup"},
        },
        "data": data,
    }


def test_save_accepts_comment_confirmation(bot_module, monkeypatch):
    bot = bot_module
    monkeypatch.setattr(config, "QUERY_LOG", True)
    monkeypatch.setattr(config, "ADMIN_USER_IDS", {99})
    qid = db.log_query(
        bot.conn,
        question="Q?",
        chat_ids=[-100123],
        window_ids=[1],
        cited_ids=[1],
        latency_ms=1,
        model="m",
        user_id=12,
        answer="A.",
    )
    assert qid is not None
    bot._pending_review[(-100123, 12)] = {
        "query_id": qid,
        "rating": 3,
        "comment": "noted",
        "wrong_source": True,
        "started": time.monotonic(),
        "draft_id": 1,
        "answer_message_id": 50,
        "prompt_message_id": 10,
        "confirm_message_id": 20,
    }
    sent: list[str] = []

    async def capture(bot_obj, uid, text):
        sent.append(text)
        return True

    monkeypatch.setattr(bot, "_dm_admin", capture)
    session = AsyncMock()
    telegram = Bot("123:token", session=session)
    telegram.edit_message_reply_markup = AsyncMock()

    async def run():
        update = Update.model_validate(
            {"update_id": 8, "callback_query": _review_callback(f"rev:save:{qid}:3:1", 20)}
        )
        await bot.dp.feed_update(telegram, update)
        assert bot._pending_review.get((-100123, 12)) is None
        rows = db.list_reviews(bot.conn, limit=5)
        assert rows and int(rows[0]["rating"]) == 3
        assert sent and "noted" in sent[0]

    asyncio.run(run())


def test_stale_cancel_keeps_replacement_draft(bot_module, monkeypatch):
    bot = bot_module
    monkeypatch.setattr(config, "QUERY_LOG", True)
    qid = db.log_query(
        bot.conn,
        question="Q?",
        chat_ids=[-100123],
        window_ids=[1],
        cited_ids=[],
        latency_ms=1,
        model="m",
        user_id=12,
        answer="A.",
    )
    assert qid is not None
    draft = {
        "query_id": qid,
        "rating": 4,
        "comment": "keep",
        "wrong_source": False,
        "started": time.monotonic(),
        "draft_id": 2,
        "answer_message_id": 50,
        "prompt_message_id": 80,
    }
    bot._pending_review[(-100123, 12)] = draft
    session = AsyncMock()
    telegram = Bot("123:token", session=session)

    async def run():
        update = Update.model_validate(
            {"update_id": 9, "callback_query": _review_callback(f"rev:cancel:{qid}", 70)}
        )
        await bot.dp.feed_update(telegram, update)
        assert bot._pending_review[(-100123, 12)]["draft_id"] == 2
        assert bot._pending_review[(-100123, 12)]["comment"] == "keep"
        assert session.await_args.args[1].text == i18n.t("en", "rate_unavailable")

    asyncio.run(run())


def test_cancel_command_restores_answer_actions(bot_module, monkeypatch):
    bot = bot_module
    monkeypatch.setattr(config, "QUERY_LOG", True)
    monkeypatch.setattr(bot, "_ensure_member", AsyncMock(return_value=True))
    qid = db.log_query(
        bot.conn,
        question="Q?",
        chat_ids=[-100123],
        window_ids=[1],
        cited_ids=[1],
        latency_ms=1,
        model="m",
        user_id=12,
        answer="A.",
        abstain=False,
    )
    assert qid is not None
    bot._pending_review[(-100123, 12)] = {
        "query_id": qid,
        "rating": 2,
        "comment": None,
        "wrong_source": True,
        "started": time.monotonic(),
        "draft_id": 3,
        "answer_message_id": 50,
        "prompt_message_id": 60,
        "confirm_message_id": 61,
    }
    edits: list[dict] = []

    async def edit(**kwargs):
        edits.append(kwargs)

    message = SimpleNamespace(
        chat=SimpleNamespace(id=-100123),
        from_user=SimpleNamespace(id=12),
        reply=AsyncMock(),
    )
    telegram = SimpleNamespace(edit_message_reply_markup=edit)

    async def run():
        await bot.cmd_cancel(message, telegram)

    asyncio.run(run())
    assert (-100123, 12) not in bot._pending_review
    by_id = {item["message_id"]: item for item in edits}
    assert 60 in by_id and by_id[60]["reply_markup"] is None
    assert 61 in by_id and by_id[61]["reply_markup"] is None
    labels = {b.callback_data for b in _buttons(by_id[50]["reply_markup"])}
    assert f"rate:{qid}" in labels
    assert f"miss:{qid}" in labels


def test_stale_prompt_does_not_bind_newer_draft(bot_module, monkeypatch):
    from aiogram.types import Message

    bot = bot_module
    monkeypatch.setattr(config, "QUERY_LOG", True)
    qid = db.log_query(
        bot.conn,
        question="Q?",
        chat_ids=[-100123],
        window_ids=[1],
        cited_ids=[],
        latency_ms=1,
        model="m",
        user_id=12,
        answer="A.",
    )
    assert qid is not None
    replacement: dict = {}

    async def fake_reply(self, *args, **kwargs):
        bot._arm_pending_review(
            self, user_id=12, query_id=qid, wrong_source=False, rating=1
        )
        replacement["draft_id"] = bot._pending_review[(-100123, 12)]["draft_id"]
        return Message.model_validate(
            {
                "message_id": 77,
                "date": 1700000000,
                "chat": {"id": -100123, "type": "supergroup"},
            }
        )

    async def fake_edit(self, *args, **kwargs):
        return None

    monkeypatch.setattr(Message, "reply", fake_reply)
    monkeypatch.setattr(Message, "edit_reply_markup", fake_edit)
    session = AsyncMock()
    telegram = Bot("123:token", session=session)

    async def run():
        update = Update.model_validate(
            {
                "update_id": 10,
                "callback_query": _review_callback(f"rate:{qid}:4", 50),
            }
        )
        await bot.dp.feed_update(telegram, update)
        slot = bot._pending_review[(-100123, 12)]
        assert slot["draft_id"] == replacement["draft_id"]
        assert slot.get("prompt_message_id") is None
        assert slot["rating"] == 1

    asyncio.run(run())


def test_comment_confirmation_binds_only_the_same_draft(bot_module):
    from aiogram.types import Message

    bot = bot_module
    key = (-100123, 12)
    bot._pending_review[key] = {
        "query_id": 1,
        "rating": 4,
        "comment": None,
        "started": time.monotonic(),
        "draft_id": 9,
        "answer_message_id": 50,
        "prompt_message_id": 10,
    }

    async def reply_same(*args, **kwargs):
        return Message.model_validate(
            {
                "message_id": 33,
                "date": 1700000000,
                "chat": {"id": -100123, "type": "private"},
            }
        )

    telegram = Bot("123:token", session=AsyncMock())
    message = SimpleNamespace(
        chat=SimpleNamespace(id=-100123),
        from_user=SimpleNamespace(id=12),
        message_id=50,
        reply_to_message=SimpleNamespace(message_id=10),
        text="hello",
        caption=None,
        reply=reply_same,
        bot=telegram,
    )

    async def run_same():
        assert await bot._consume_pending_review(message)

    asyncio.run(run_same())
    assert bot._pending_review[key]["confirm_message_id"] == 33
    assert bot._pending_review[key]["comment"] == "hello"

    bot._pending_review[key] = {
        "query_id": 1,
        "rating": 4,
        "comment": None,
        "started": time.monotonic(),
        "draft_id": 9,
        "answer_message_id": 50,
        "prompt_message_id": 10,
    }

    async def reply_replaces(*args, **kwargs):
        bot._arm_pending_review(
            message, user_id=12, query_id=1, wrong_source=False, rating=2
        )
        return Message.model_validate(
            {
                "message_id": 44,
                "date": 1700000000,
                "chat": {"id": -100123, "type": "private"},
            }
        )

    message.reply = reply_replaces

    async def run_replace():
        assert await bot._consume_pending_review(message)

    asyncio.run(run_replace())
    assert bot._pending_review[key].get("confirm_message_id") is None
    assert bot._pending_review[key]["rating"] == 2



def test_pick_zero_skip_comment_and_submit_without_qa(bot_module, monkeypatch):
    bot = bot_module
    monkeypatch.setattr(config, "QUERY_LOG", True)
    monkeypatch.setattr(config, "ADMIN_USER_IDS", {99})
    monkeypatch.setattr(bot, "_sources_visible_to", AsyncMock(return_value=True))
    dm = AsyncMock(return_value=True)
    monkeypatch.setattr(bot, "_dm_admin", dm)
    qid = db.log_query(
        bot.conn,
        question="original question",
        chat_ids=[-100123],
        window_ids=[1],
        cited_ids=[1],
        latency_ms=1,
        model="m",
        user_id=12,
        answer="original answer",
    )
    assert qid is not None
    answer_message = _review_callback("", 50)["message"]

    async def telegram_response(_bot, method, **kwargs):
        if isinstance(method, SendMessage):
            mid = 60 if method.text == i18n.t("en", "rate_comment_prompt") else 61
            return Message.model_validate({**answer_message, "message_id": mid})
        return True

    session = AsyncMock(side_effect=telegram_response)
    telegram = Bot("123:token", session=session)

    async def run():
        async def press(update_id, data, message_id):
            update = Update.model_validate(
                {"update_id": update_id, "callback_query": _review_callback(data, message_id)}
            )
            await bot.dp.feed_update(telegram, update)

        await press(1, f"rate:{qid}", 50)
        picker, = [
            call.args[1].reply_markup
            for call in session.await_args_list
            if isinstance(call.args[1], EditMessageReplyMarkup)
        ]
        assert [b.text for b in _buttons(picker) if b.text.isdigit()] == list("012345")

        await press(2, f"rate:{qid}:0", 50)
        prompt = next(
            call.args[1] for call in session.await_args_list if isinstance(call.args[1], SendMessage)
        )
        assert f"rev:save:{qid}:0:0" in [b.callback_data for b in _buttons(prompt.reply_markup)]
        assert db.review_count(bot.conn) == 0

        comment = Message.model_validate(
            {
                **answer_message,
                "message_id": 70,
                "from": _review_callback("", 50)["from"],
                "text": "comment later withdrawn",
                "reply_to_message": {**answer_message, "message_id": 60},
            },
            context={"bot": telegram},
        )
        assert await bot._consume_pending_review(comment)
        assert session.await_args.args[1].text == i18n.t("en", "rate_comment_received")

        await press(3, f"rev:skip:{qid}:0", 61)
        assert session.await_args.args[1].text == i18n.t("en", "rate_skip_comment")
        assert db.review_count(bot.conn) == 0
        await press(4, f"rev:save:{qid}:0:0", 60)

    asyncio.run(run())

    row, = db.list_reviews(bot.conn)
    assert (row["rating"], row["comment"], row["include_qa"]) == (0, None, 0)
    dm.assert_awaited_once()
    _, admin_id, text = dm.await_args.args
    assert admin_id == 99
    assert "rating 0/5" in text
    assert "original question" not in text and "original answer" not in text


def test_expired_review_reply_restores_actions_without_consuming_text(bot_module, monkeypatch):
    bot = bot_module
    monkeypatch.setattr(config, "QUERY_LOG", True)
    key = (-100123, 12)
    qid = db.log_query(
        bot.conn,
        question="Q",
        chat_ids=[key[0]],
        window_ids=[1],
        cited_ids=[1],
        latency_ms=1,
        model="m",
        user_id=key[1],
        answer="A",
    )
    assert qid is not None
    bot._pending_review[key] = {
        "query_id": qid,
        "rating": 5,
        "started": time.monotonic() - bot._ASK_PENDING_SECONDS - 1,
        "draft_id": 1,
        "answer_message_id": 50,
        "prompt_message_id": 60,
    }
    edit = AsyncMock()
    reply = SimpleNamespace(
        bot=SimpleNamespace(edit_message_reply_markup=edit),
        chat=SimpleNamespace(id=key[0]),
        from_user=SimpleNamespace(id=key[1]),
        reply_to_message=SimpleNamespace(message_id=60),
        text="late reply",
        reply=AsyncMock(),
    )

    assert asyncio.run(bot._consume_pending_review(reply)) is False

    assert key not in bot._pending_review
    reply.reply.assert_not_awaited()
    assert db.review_count(bot.conn) == 0
    answer_edit, prompt_edit = [call.kwargs for call in edit.await_args_list]
    assert (answer_edit["chat_id"], answer_edit["message_id"]) == (key[0], 50)
    assert {b.callback_data for b in _buttons(answer_edit["reply_markup"])} == {
        f"rate:{qid}", f"miss:{qid}"
    }
    assert prompt_edit == {"chat_id": key[0], "message_id": 60, "reply_markup": None}
