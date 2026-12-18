"""The Telegram bot: aiogram wrapper around retrieve + answer, plus live ingest.

Pinned to a main supergroup (`TELEGRAM_CHAT_ID`). Extra source chats can be
listed in `TELEGRAM_CHAT_IDS`. Replies when @mentioned in the main group
(including a bare @mention as a reply to someone else's question) or when
someone replies to one of its own messages. Requires privacy mode OFF in
BotFather, or it receives no group messages to index at all.

DM behaviour: any plain message is a question, if the sender is a member of
the main group. Search follows `SEARCH_CHAT_SCOPE` / `SEARCH_CHAT_ACCESS`.
"""

import asyncio
import logging
import socket
import threading
import time

from collections import defaultdict, deque

from aiogram import Bot, Dispatcher, F, html
from aiogram.client.session.aiohttp import AiohttpSession
from aiogram.client.session.middlewares.base import (
    BaseRequestMiddleware,
    NextRequestMiddlewareType,
)
from aiogram.enums import ChatType
from aiogram.exceptions import (
    TelegramBadRequest,
    TelegramForbiddenError,
    TelegramNetworkError,
    TelegramRetryAfter,
)
from aiogram.filters import Command
from aiogram.methods.base import TelegramMethod, TelegramType
from aiogram.types import (
    BotCommand,
    BotCommandScopeChat,
    BotCommandScopeChatMember,
    BotCommandScopeDefault,
    CallbackQuery,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from . import adminlog, answer, chat_scope, config, cooldown, db, embed, faq, followup, i18n, ichbin, index, logconfig, membership, people, retrieve, reviews
from .info import (
    format_info,
    format_latency,
    format_stats,
    format_term_df,
    last_update,
    parse_stats_df_args,
    telegram_chunks,
)
from .ingest import live
from .ingest.export import desktop_ids_for

logconfig.setup()
log = logging.getLogger("answerbot")

dp = Dispatcher()
# One shared connection, used from worker threads (asyncio.to_thread), so it's
# opened without the same-thread guard and every access is serialized by a lock.
conn = db.connect(check_same_thread=False)
_db_lock = threading.Lock()
# Indexing (window rebuild + encode) is serialized separately so ingest and
# SQLite search can proceed while SentenceTransformer is running. Query and
# passage encode share _embed_lock so they never overlap on the model.
_index_lock = asyncio.Lock()
_embed_lock = asyncio.Lock()
_answers = cooldown.Cooldown(config.ANSWER_COOLDOWN_SECONDS)
_user_quota = cooldown.Quota(config.ANSWER_MAX_PER_USER_PER_HOUR)
_global_quota = cooldown.Quota(config.ANSWER_MAX_PER_HOUR)
_members = membership.MembershipCache(config.MEMBERSHIP_CACHE_SECONDS)
_history: dict[tuple[int, int], deque[str]] = defaultdict(lambda: deque(maxlen=4))
_admin_errors = adminlog.AdminErrorHandler()
_lang_cache: dict[int, str] = {}
# (chat_id, user_id) -> monotonic time /ask or /similar_people was issued with no follow-up yet.
_pending_ask: dict[tuple[int, int], float] = {}
_pending_similar: dict[tuple[int, int], float] = {}
# query_id, rating, comment, wrong_source_eligible, started monotonic
_pending_review: dict[tuple[int, int], dict] = {}
_ASK_PENDING_SECONDS = 5 * 60
_ichbin_lock = asyncio.Lock()
# In-flight retrieve+answer tasks, cancelled by /cancel.
_in_flight: dict[tuple[int, int], set[asyncio.Task]] = defaultdict(set)
_chat_title = ""
_chat_titles: dict[int, str] = {}
_resolve_lock = asyncio.Lock()
_resolve_task: asyncio.Task | None = None
_resolve_progress: dict[str, int | str] = {}
_RESOLVE_PROGRESS_EVERY = 20
# Smoothed ask duration (seconds) for an optional progress bar while searching.
_typical_ask_s: float | None = None


async def _db(fn, *args, **kwargs):
    """Run a blocking DB call off the event loop, one at a time."""
    def locked():
        with _db_lock:
            return fn(*args, **kwargs)

    return await asyncio.to_thread(locked)


async def _embed(fn, *args):
    """Run one SentenceTransformer encode at a time, off the DB lock."""
    async with _embed_lock:
        return await asyncio.to_thread(fn, *args)


def _encode_job_texts(texts: list[str], on_progress=None):
    return embed.encode_passages(
        texts, batch_size=64, progress=False, on_progress=on_progress
    )


async def _apply_jobs(jobs: list[index.EmbedJob], progress: dict | None = None) -> dict:
    """Encode off the DB lock, then write vectors under it."""
    windows = 0
    encoded = 0
    total_pending = sum(len(job.pending_texts) for job in jobs)
    if progress is not None:
        progress["total"] = total_pending
        progress["done"] = 0
    for job in jobs:
        vecs = None
        if job.pending_texts:
            on_progress = None
            if progress is not None:
                start = encoded

                def on_progress(done: int, _n: int, start: int = start) -> None:
                    progress["done"] = start + done

            vecs = await _embed(_encode_job_texts, job.pending_texts, on_progress)
            encoded += len(job.pending_texts)
            if progress is not None:
                progress["done"] = encoded
        windows += await _db(index.apply_job, conn, job, vecs)
    return {"chats": len(jobs), "windows": windows}


async def index_chats(
    chat_id: int | list[int] | None,
    *,
    lookback: int = 0,
    force: bool = False,
    full: bool = False,
    progress: dict | None = None,
    refresh_faq: bool = False,
) -> dict:
    """Rebuild windows (and encode) without holding the DB lock during embed."""
    async with _index_lock:
        if full:
            jobs = await _db(index.plan_reindex, conn, chat_id)
        else:
            jobs = await _db(index.plan_update, conn, chat_id, lookback, force)
        result = await _apply_jobs(jobs, progress)
        if full:
            await _db(index.mark_embed_passage, conn)
        if refresh_faq and config.FAQ_ENABLED:
            try:
                sha = await asyncio.to_thread(faq.remote_sha)
                if not await _db(faq.is_current, conn, sha):
                    fetched = await asyncio.to_thread(faq.fetch_repo)
                    await _db(faq.update, conn, fetched=fetched)
            except Exception:
                log.exception("faq refresh failed")
        return result


async def _background_index(chat_id: int, *, force: bool = False) -> None:
    try:
        await index_chats(chat_id, force=force)
    except Exception:
        log.exception("background reindex failed chat_id=%s", chat_id)


async def _periodic_lookback() -> None:
    hours = config.LIVE_LOOKBACK_HOURS
    if hours <= 0:
        return
    while True:
        await asyncio.sleep(hours * 3600)
        log.info("periodic lookback: last %s days", config.UPDATE_LOOKBACK_DAYS)
        try:
            await index_chats(
                _source_chat_ids(),
                lookback=config.UPDATE_LOOKBACK_DAYS,
                refresh_faq=True,
            )
        except Exception:
            log.exception("periodic lookback failed")


def _configured_chat() -> int:
    chat_id = config.TELEGRAM_CHAT_ID
    if chat_id is None:
        raise RuntimeError("TELEGRAM_CHAT_ID is not set")
    return chat_id


def _source_chat_ids() -> list[int]:
    ids = list(config.TELEGRAM_CHAT_IDS)
    return ids or [_configured_chat()]


def _remember_chat_title(chat_id: int, title: str | None) -> str:
    global _chat_title
    label = (title or "").strip() or str(chat_id)
    _chat_titles[chat_id] = label
    if chat_id == _configured_chat():
        _chat_title = label
    return label


def _titles_for(chat_id: int | list[int]) -> dict[int, str]:
    ids = chat_id if isinstance(chat_id, list) else [chat_id]
    return {cid: _chat_titles.get(cid, str(cid)) for cid in ids}


async def _refresh_chat_title(bot: Bot, message: Message | None = None) -> str:
    """Telegram title of TELEGRAM_CHAT_ID (same source as the startup stats DM)."""
    main = _configured_chat()
    if (
        message is not None
        and message.chat.type in (ChatType.GROUP, ChatType.SUPERGROUP)
        and message.chat.id == main
        and message.chat.title
    ):
        return _remember_chat_title(main, message.chat.title)
    try:
        chat = await bot.get_chat(main)
        return _remember_chat_title(main, chat.title)
    except Exception:
        if not _chat_title:
            _remember_chat_title(main, None)
        return _chat_titles.get(main, str(main))


async def _refresh_source_titles(bot: Bot) -> None:
    for cid in _source_chat_ids():
        try:
            chat = await bot.get_chat(cid)
            _remember_chat_title(cid, chat.title)
        except Exception:
            _remember_chat_title(cid, None)
            log.warning("cannot reach chat_id=%s", cid)


def _ask_key(message: Message) -> tuple[int, int] | None:
    if message.from_user is None:
        return None
    return (message.chat.id, message.from_user.id)


async def _cancel_pending_ask(message: Message, bot: Bot | None = None) -> None:
    key = _ask_key(message)
    if key is None:
        return
    _pending_ask.pop(key, None)
    _pending_similar.pop(key, None)
    bound = bot if bot is not None else getattr(message, "bot", None)
    await _release_pending_review(bound, key)


def _arm_pending_ask(message: Message) -> None:
    key = _ask_key(message)
    if key is not None:
        _pending_similar.pop(key, None)
        _pending_ask[key] = time.monotonic()


def _arm_pending_similar(message: Message) -> None:
    key = _ask_key(message)
    if key is not None:
        _pending_ask.pop(key, None)
        _pending_similar[key] = time.monotonic()


def _pending_similar_ready(message: Message) -> bool:
    key = _ask_key(message)
    if key is None:
        return False
    started = _pending_similar.get(key)
    if started is None:
        return False
    if time.monotonic() - started > _ASK_PENDING_SECONDS:
        _pending_similar.pop(key, None)
        return False
    return True


def _pending_ask_ready(message: Message) -> bool:
    key = _ask_key(message)
    if key is None:
        return False
    started = _pending_ask.get(key)
    if started is None:
        return False
    if time.monotonic() - started > _ASK_PENDING_SECONDS:
        _pending_ask.pop(key, None)
        return False
    return True


def _track_in_flight(key: tuple[int, int]) -> asyncio.Task | None:
    task = asyncio.current_task()
    if task is not None:
        _in_flight[key].add(task)
    return task


def _untrack_in_flight(key: tuple[int, int], task: asyncio.Task | None) -> None:
    if task is None:
        return
    tasks = _in_flight.get(key)
    if not tasks:
        return
    tasks.discard(task)
    if not tasks:
        _in_flight.pop(key, None)


def _cancel_in_flight(key: tuple[int, int]) -> int:
    """Cancel this user's running searches. Returns how many tasks were cancelled."""
    tasks = _in_flight.pop(key, set())
    n = 0
    for task in tasks:
        if not task.done():
            task.cancel()
            n += 1
    return n


def _non_admin_in_flight() -> bool:
    """True if a non-admin retrieve+answer is running."""
    admins = config.ADMIN_USER_IDS
    for (_chat_id, user_id), tasks in _in_flight.items():
        if user_id in admins:
            continue
        if any(not t.done() for t in tasks):
            return True
    return False


def _span_lines(s: dict, lang: str) -> str:
    first, last = s.get("first_message"), s.get("last_message")
    if not first or not last:
        return ""
    return i18n.t(lang, "stats_span", first=first, last=last)


def _is_main_chat(chat_id: int) -> bool:
    return chat_scope.is_main_chat(chat_id, config.TELEGRAM_CHAT_ID)


def _is_source_chat(chat_id: int) -> bool:
    return chat_scope.is_source_chat(chat_id, _source_chat_ids())


async def _user_in_chat(bot: Bot, user_id: int, chat_id: int) -> bool:
    """Whether this user is currently a member of `chat_id` (TTL-cached)."""
    cached = _members.get(user_id, chat_id)
    if cached is not None:
        return cached
    try:
        member = await bot.get_chat_member(chat_id, user_id)
        ok = membership.is_chat_member(member)
    except Exception:
        ok = False
    _members.remember(user_id, chat_id, ok)
    return ok


async def _user_in_configured_chat(bot: Bot, user_id: int) -> bool:
    """Whether this user is currently a member of TELEGRAM_CHAT_ID."""
    return await _user_in_chat(bot, user_id, _configured_chat())


async def _search_chats_for(bot: Bot, user_id: int | None) -> list[int]:
    """Explicit allow-list for one question. Empty means no chats, not all chats."""
    return await chat_scope.resolve_search_chats(
        user_id=user_id,
        main_id=_configured_chat(),
        configured=_source_chat_ids(),
        scope=config.SEARCH_CHAT_SCOPE,
        access=config.SEARCH_CHAT_ACCESS,
        is_member=lambda uid, cid: _user_in_chat(bot, uid, cid),
    )


async def _sources_visible_to(
    bot: Bot, user_id: int, chat_ids: list[int] | None
) -> bool:
    """Whether this user may see an answer drawn from `chat_ids`.

    Unknown source chats fail closed. The same allow-list used for search
    applies to administrators; the role does not widen it.
    """
    if chat_ids is None:
        return False
    allowed = set(await _search_chats_for(bot, user_id))
    return all(int(chat_id) in allowed for chat_id in chat_ids)


async def _lang_for(user_id: int | None) -> str:
    if not user_id:
        return i18n.DEFAULT_LANG
    cached = _lang_cache.get(user_id)
    if cached is not None:
        return cached
    lang = await _db(db.get_user_lang, conn, user_id)
    _lang_cache[user_id] = lang
    return lang


async def _set_lang(user_id: int, lang: str) -> str:
    lang = await _db(db.set_user_lang, conn, user_id, lang)
    _lang_cache[user_id] = lang
    return lang


def commands_for_user(lang: str, user_id: int) -> list[BotCommand]:
    lang = i18n.normalize_lang(lang)
    cmds = [BotCommand(command=name, description=desc) for name, desc in i18n.COMMAND_SPECS[lang]]
    if user_id not in config.ADMIN_USER_IDS:
        cmds = [c for c in cmds if c.command not in i18n.ADMIN_COMMANDS]
    return cmds


def _settings_keyboard(lang: str) -> InlineKeyboardMarkup:
    next_label = i18n.LANG_NATIVE_NAME[i18n.next_ui_lang(lang)]
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=i18n.t(lang, "settings_lang_btn", next_lang_label=next_label),
                    callback_data="settings:toggle_lang",
                )
            ]
        ]
    )


def _answer_action_keyboard(
    lang: str, *, query_id: int, show_wrong_source: bool
) -> InlineKeyboardMarkup:
    row: list[InlineKeyboardButton] = []
    if show_wrong_source:
        row.append(
            InlineKeyboardButton(
                text=i18n.t(lang, "wrong_source"),
                callback_data=f"miss:{query_id}",
            )
        )
    row.append(
        InlineKeyboardButton(
            text=i18n.t(lang, "rate_answer"),
            callback_data=f"rate:{query_id}",
        )
    )
    return InlineKeyboardMarkup(inline_keyboard=[row])


def _rating_picker_keyboard(lang: str, query_id: int) -> InlineKeyboardMarkup:
    nums = [
        InlineKeyboardButton(text=str(n), callback_data=f"rate:{query_id}:{n}")
        for n in range(6)
    ]
    cancel = InlineKeyboardButton(
        text=i18n.t(lang, "rate_cancel"), callback_data=f"rev:cancel:{query_id}"
    )
    return InlineKeyboardMarkup(inline_keyboard=[nums[:3], nums[3:], [cancel]])


def _review_submit_keyboard(lang: str, query_id: int, rating: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=i18n.t(lang, "rate_skip_comment"),
                    callback_data=f"rev:skip:{query_id}:{rating}",
                )
            ],
            [
                InlineKeyboardButton(
                    text=i18n.t(lang, "rate_submit"),
                    callback_data=f"rev:save:{query_id}:{rating}:1",
                ),
                InlineKeyboardButton(
                    text=i18n.t(lang, "rate_submit_no_qa"),
                    callback_data=f"rev:save:{query_id}:{rating}:0",
                ),
            ],
            [
                InlineKeyboardButton(
                    text=i18n.t(lang, "rate_cancel"),
                    callback_data=f"rev:cancel:{query_id}",
                )
            ],
        ]
    )


async def _finish_review_cleanup(
    bot: Bot, key: tuple[int, int], payload: dict
) -> None:
    """Drop cleanup metadata only after keyboard restoration succeeds."""
    draft_id = payload.get("draft_id")
    try:
        restored = await _restore_review_controls(bot, key[0], key[1], payload)
    except Exception:
        log.warning(
            "review control restore failed chat=%s user=%s",
            key[0],
            key[1],
            exc_info=True,
        )
        return
    if not restored:
        return
    current = _pending_review.get(key)
    if current is not None and current.get("draft_id") == draft_id:
        _pending_review.pop(key, None)


async def _pending_review_ready(bot: Bot, message: Message) -> dict | None:
    key = _ask_key(message)
    if key is None:
        return None
    payload = _pending_review.get(key)
    if payload is None:
        return None
    if payload.get("cleanup_only"):
        await _finish_review_cleanup(bot, key, payload)
        return None
    started = float(payload.get("started", 0))
    if time.monotonic() - started > _ASK_PENDING_SECONDS:
        payload["cleanup_only"] = True
        await _finish_review_cleanup(bot, key, payload)
        return None
    return payload


def _review_draft_valid(
    payload: dict | None, *, query_id: int, rating: int | None = None
) -> bool:
    if payload is None:
        return False
    if payload.get("cleanup_only"):
        return False
    if int(payload.get("query_id", -1)) != query_id:
        return False
    if rating is not None:
        draft_rating = payload.get("rating")
        if draft_rating is None:
            return False
        if int(draft_rating) != rating:
            return False
    started = float(payload.get("started", 0))
    if time.monotonic() - started > _ASK_PENDING_SECONDS:
        return False
    return True


def _pop_pending_review_if_same(key: tuple[int, int], finished: dict) -> None:
    current = _pending_review.get(key)
    if current is not None and current.get("draft_id") == finished.get("draft_id"):
        _pending_review.pop(key, None)


def _review_live_control_ids(payload: dict) -> set[int]:
    ids: set[int] = set()
    for field in ("prompt_message_id", "confirm_message_id"):
        value = payload.get(field)
        if value is not None:
            ids.add(int(value))
    return ids


def _callback_matches_review_control(payload: dict, message_id: int) -> bool:
    """Accept the bound prompt and the later comment-saved confirmation.

    Before either exists, the rating picker on the answer message is the control.
    A stale prompt from an older attempt does not match a replacement draft.
    """
    ids = _review_live_control_ids(payload)
    if ids:
        return message_id in ids
    answer_mid = payload.get("answer_message_id")
    if answer_mid is not None:
        return message_id == int(answer_mid)
    return True


def _set_review_field_if_same(
    key: tuple[int, int], draft_id: object, field: str, value: int
) -> None:
    current = _pending_review.get(key)
    if current is not None and current.get("draft_id") == draft_id:
        current[field] = value


def _review_slot_allows_restore(key: tuple[int, int], payload: dict) -> bool:
    current = _pending_review.get(key)
    if current is None:
        return True
    return current.get("draft_id") == payload.get("draft_id")


def _telegram_markup_unchanged(exc: TelegramBadRequest) -> bool:
    return "message is not modified" in str(exc).lower()


async def _restore_review_controls(
    bot: Bot, chat_id: int, user_id: int, payload: dict
) -> bool:
    """Put Rate / Wrong source back on the answer and drop leftover control keyboards."""
    key = (chat_id, user_id)
    query_id = int(payload["query_id"])
    row = await _db(db.get_query_for_review, conn, query_id, user_id)
    lang = await _lang_for(user_id)
    if not _review_slot_allows_restore(key, payload):
        return False
    wrong = reviews.wrong_source_eligible(row) if row else bool(payload.get("wrong_source"))
    markup = _answer_action_keyboard(lang, query_id=query_id, show_wrong_source=wrong)
    answer_mid = payload.get("answer_message_id")
    answer_ok = answer_mid is None
    if answer_mid is not None:
        try:
            await bot.edit_message_reply_markup(
                chat_id=chat_id,
                message_id=int(answer_mid),
                reply_markup=markup,
            )
            answer_ok = True
        except TelegramBadRequest as e:
            answer_ok = _telegram_markup_unchanged(e)
    for field in ("prompt_message_id", "confirm_message_id"):
        mid = payload.get(field)
        if mid is None or (answer_mid is not None and int(mid) == int(answer_mid)):
            continue
        if not _review_slot_allows_restore(key, payload):
            return answer_ok
        try:
            await bot.edit_message_reply_markup(
                chat_id=chat_id, message_id=int(mid), reply_markup=None
            )
        except TelegramBadRequest:
            pass
    return answer_ok


async def _release_pending_review(bot: Bot | None, key: tuple[int, int] | None) -> bool:
    if key is None:
        return False
    payload = _pending_review.get(key)
    if payload is None:
        return False
    payload["cleanup_only"] = True
    if bot is not None:
        await _finish_review_cleanup(bot, key, payload)
    return True


def _arm_pending_review(
    message: Message,
    *,
    user_id: int,
    query_id: int,
    wrong_source: bool,
    rating: int | None = None,
) -> None:
    key = (message.chat.id, user_id)
    _pending_ask.pop(key, None)
    _pending_similar.pop(key, None)
    _pending_review[key] = {
        "query_id": query_id,
        "rating": rating,
        "comment": None,
        "wrong_source": wrong_source,
        "started": time.monotonic(),
        "draft_id": time.monotonic(),
        "answer_message_id": message.message_id,
        "prompt_message_id": None,
    }


async def _finalize_review(
    bot: Bot,
    user_id: int,
    chat_id: int,
    query_id: int,
    rating: int,
    include_qa: bool,
    comment: str | None,
    *,
    finished_draft: dict | None = None,
) -> bool:
    saved = await _db(
        db.save_review,
        conn,
        query_id=query_id,
        user_id=user_id,
        rating=rating,
        comment=comment,
        include_qa=include_qa,
        notify_admin_ids=sorted(config.ADMIN_USER_IDS),
    )
    if not saved:
        return False
    await _flush_review_notifications(bot)
    key = (chat_id, user_id)
    if finished_draft is not None:
        _pop_pending_review_if_same(key, finished_draft)
    else:
        _pending_review.pop(key, None)
    return True


async def set_user_commands(bot: Bot, chat, user) -> None:
    """Push the command menu for this user in their saved language."""
    if chat is None or user is None:
        return
    lang = await _lang_for(user.id)
    menu = commands_for_user(lang, user.id)
    try:
        if chat.type == ChatType.PRIVATE:
            scope: BotCommandScopeChat | BotCommandScopeChatMember = BotCommandScopeChat(
                chat_id=chat.id
            )
        else:
            scope = BotCommandScopeChatMember(chat_id=chat.id, user_id=user.id)
        await bot.delete_my_commands(scope=scope)
        await bot.set_my_commands(menu, scope=scope)
    except Exception:
        log.warning("Could not set commands for user %s", user.id, exc_info=True)


async def _ensure_member(message: Message, bot: Bot) -> bool:
    """Allow the configured group, or a DM from a current member. Otherwise decline."""
    user = message.from_user
    if user is None:
        return False
    if message.chat.type in (ChatType.GROUP, ChatType.SUPERGROUP):
        return _is_main_chat(message.chat.id)
    if await _user_in_configured_chat(bot, user.id):
        return True
    lang = await _lang_for(user.id)
    await message.reply(i18n.t(lang, "not_member"))
    return False


async def _ensure_member_callback(query: CallbackQuery, bot: Bot) -> bool:
    user = query.from_user
    if user is None:
        return False
    chat = query.message.chat if query.message else None
    if chat is not None and chat.type in (ChatType.GROUP, ChatType.SUPERGROUP):
        return _is_main_chat(chat.id)
    if await _user_in_configured_chat(bot, user.id):
        return True
    lang = await _lang_for(user.id)
    await query.answer(i18n.t(lang, "not_member"), show_alert=True)
    return False


def format_answer(
    result: answer.Answer,
    lang: str,
    *,
    chat_titles: dict[int, str] | None = None,
    include_chat: bool = False,
) -> str:
    # Markdown → Telegram HTML, then [W#] → t.me links (brackets survive escaping).
    body = answer.format_answer_body(result)

    hit = result.primary_source()
    key = answer.jump_i18n_key(hit)
    if key and hit is not None:
        body += f'\n\n➡️ <a href="{hit.link()}">{i18n.t(lang, key)}</a>'

    sources = answer.format_sources_html(
        result, chat_titles=chat_titles, include_chat=include_chat
    )
    if sources:
        body += f'\n\n<b>{i18n.t(lang, "sources")}</b>\n' + sources
    return body


def _record_person(sender_id, name, username, source="live") -> None:
    people.record(conn, sender_id, name, username, source)
    conn.commit()


def _mark_miss(sender_id, reason="left") -> None:
    people.mark_miss(conn, sender_id, reason)
    conn.commit()


async def _align_export_chat_ids() -> None:
    """Rewrite Desktop-export chat ids onto configured Bot API ids if still stored."""
    moved = 0
    for target in _source_chat_ids():
        for old in desktop_ids_for(target):
            n = await _db(db.remap_chat_id, conn, old, target)
            if n:
                log.info("aligning desktop chat_id %s -> Bot API %s (%s messages)", old, target, n)
                moved += n
    if moved:
        retrieve.invalidate_cache()
        _members.invalidate()


def _fmt_quota_wait(seconds: float, lang: str) -> str:
    if seconds < 60:
        return i18n.t(lang, "wait_seconds", n=int(seconds) + 1)
    return i18n.t(lang, "wait_minutes", n=(int(seconds) + 59) // 60)


def _quota_block(user_id: int, lang: str) -> str | None:
    """If this LLM call would exceed a quota, the reply to send; else consume a slot."""
    exempt = user_id in config.ADMIN_USER_IDS
    wait = _user_quota.remaining((user_id,), exempt=exempt)
    if wait > 0:
        return i18n.t(lang, "quota_user", wait=_fmt_quota_wait(wait, lang))
    wait = _global_quota.remaining((), exempt=exempt)
    if wait > 0:
        return i18n.t(lang, "quota_global", wait=_fmt_quota_wait(wait, lang))
    if not exempt:
        _user_quota.touch((user_id,))
        _global_quota.touch(())
    return None


_THINKING_INTERVAL = 2.5


def _status_html(text: str) -> str:
    return f"<i>{html.quote(text)}</i>"


def _note_ask_latency(seconds: float) -> None:
    global _typical_ask_s
    if seconds <= 0:
        return
    if _typical_ask_s is None:
        _typical_ask_s = seconds
    else:
        _typical_ask_s = 0.7 * _typical_ask_s + 0.3 * seconds


def _seed_typical_ask(stats: dict) -> None:
    global _typical_ask_s
    if _typical_ask_s is not None:
        return
    for key in ("latency_day", "latency_week", "latency_month"):
        summary = stats.get(key)
        if summary and summary.get("median_ms"):
            _typical_ask_s = float(summary["median_ms"]) / 1000.0
            return


def _progress_html(head: str, pct: int | None, elapsed: str) -> str:
    return _status_html(i18n.progress_status(head, pct, elapsed))


async def _edit_status(msg: Message, text: str) -> None:
    try:
        await msg.edit_text(text, parse_mode="HTML")
    except TelegramBadRequest:
        pass
    except Exception:
        log.debug("status edit failed", exc_info=True)


async def _spin_progress(
    msg: Message,
    stop: asyncio.Event,
    started: float,
    head_fn,
    pct_fn,
) -> None:
    """Overwrite a status message with head + optional % bar + elapsed time."""
    while True:
        try:
            await asyncio.wait_for(stop.wait(), timeout=_THINKING_INTERVAL)
            return
        except TimeoutError:
            pass
        elapsed = i18n.fmt_elapsed(time.monotonic() - started)
        await _edit_status(msg, _progress_html(head_fn(), pct_fn(), elapsed))


async def _spin_thinking(
    msg: Message, lang: str, stop: asyncio.Event, last: str, started: float
) -> None:
    """Overwrite the placeholder with a fresh synonym until `stop` is set."""

    def head() -> str:
        nonlocal last
        last = i18n.thinking_phrase(lang, last)
        return last

    def pct() -> int | None:
        return i18n.estimated_pct(time.monotonic() - started, _typical_ask_s)

    await _spin_progress(msg, stop, started, head, pct)


async def _stop_thinking(stop: asyncio.Event, task: asyncio.Task | None) -> None:
    stop.set()
    if task is None:
        return
    try:
        await task
    except asyncio.CancelledError:
        pass


async def _abandon_search(
    thinking: Message | None,
    stop: asyncio.Event,
    spinner: asyncio.Task | None,
    lang: str,
) -> None:
    """Stop the spinner and drop the placeholder so a cancelled search leaves no status."""
    await _stop_thinking(stop, spinner)
    if thinking is None:
        return
    try:
        await thinking.delete()
    except Exception:
        try:
            await thinking.edit_text(
                _status_html(i18n.t(lang, "search_cancelled")), parse_mode="HTML"
            )
        except Exception:
            log.debug("cancel status update failed", exc_info=True)


async def respond(message: Message, question: str, chat_id: int | list[int]) -> None:
    user_id = message.from_user.id if message.from_user else 0
    lang = await _lang_for(user_id)
    if not question.strip():
        await message.reply(i18n.t(lang, "ask_empty"))
        return
    wait = _answers.remaining(
        (user_id, message.chat.id),
        exempt=user_id in config.ADMIN_USER_IDS,
    )
    if wait > 0:
        await message.reply(
            i18n.t(lang, "cooldown", wait=_fmt_quota_wait(wait, lang))
        )
        return
    _answers.touch((user_id, message.chat.id))

    key = (message.chat.id, user_id)
    thinking: Message | None = None
    spinner: asyncio.Task | None = None
    stop = asyncio.Event()
    tracked = _track_in_flight(key)
    t0 = time.monotonic()
    try:
        pin = None
        prior = _history[key][-1] if _history[key] else None
        force = False
        reply = message.reply_to_message
        if reply is not None:
            me = await message.bot.me()
            reply_from_bot = bool(
                reply.from_user and reply.from_user.id == me.id
            )
            prior, force = followup.search_prior_for_reply(
                question,
                history_prior=prior,
                reply_text=reply.text or reply.caption,
                reply_from_bot=reply_from_bot,
            )
            # A reply to someone else's message is the thread to answer about.
            # A reply to the bot stays on the previous question, not the bot's text.
            if not reply_from_bot:
                pin = (reply.chat.id, reply.message_id)
        search_q = followup.rewrite(question, prior, force=force)

        phrase = i18n.thinking_phrase(lang)
        thinking = await message.reply(
            _progress_html(
                phrase,
                i18n.estimated_pct(0, _typical_ask_s),
                i18n.fmt_elapsed(0),
            ),
            parse_mode="HTML",
        )
        spinner = asyncio.create_task(
            _spin_thinking(thinking, lang, stop, phrase, t0)
        )
        # Search the last scheduled index. Live ingest + periodic lookback
        # (and /reindex) refresh windows; doing that on every question pegs CPU.
        # Encode off the SQLite lock so another asker's ingest/search is not
        # stuck behind SentenceTransformer.
        query_vec = await _embed(embed.encode_query, search_q)
        search_t0 = time.monotonic()
        extra_k = config.ADMIN_EXTRA_K if user_id in config.ADMIN_USER_IDS else 0
        if extra_k > 0:
            hits, spare = await _db(
                retrieve.search_with_extra,
                conn,
                search_q,
                chat_id,
                query_vec=query_vec,
                extra_k=extra_k,
                pin=pin,
            )
        else:
            hits = await _db(
                retrieve.search, conn, search_q, chat_id, query_vec=query_vec, pin=pin
            )
            spare = []
        search_ms = int((time.monotonic() - search_t0) * 1000)
        if hits:
            blocked = _quota_block(user_id, lang)
            if blocked:
                await _stop_thinking(stop, spinner)
                spinner = None
                await thinking.edit_text(blocked)
                return

        titles = _titles_for(chat_id)
        include_chat = len(titles) > 1

        def complete():
            return answer.complete_answer(question, hits, chat_titles=titles)

        llm_t0 = time.monotonic()
        result = await asyncio.to_thread(complete)
        llm_ms = int((time.monotonic() - llm_t0) * 1000) if hits else None
        query_id = await _db(
            answer._record,
            conn,
            question,
            chat_id,
            result,
            t0,
            None,
            user_id or None,
            search_ms=search_ms,
            llm_ms=llm_ms,
        )
        _note_ask_latency(time.monotonic() - t0)
        _history[key].append(question)
        await _stop_thinking(stop, spinner)
        spinner = None
        body = format_answer(
            result, lang, chat_titles=titles, include_chat=include_chat
        )
        followups: list[str] = []
        if spare:
            body, followups = answer.append_spare_spoilers(
                body,
                spare,
                i18n.t(lang, "extra_excerpts", n=len(spare)),
                chat_titles=titles,
                include_chat=include_chat,
            )
        keyboard = None
        if query_id and user_id:
            keyboard = _answer_action_keyboard(
                lang,
                query_id=query_id,
                show_wrong_source=bool(result.cited_hits() and not result.abstain),
            )
        await thinking.edit_text(
            body,
            reply_markup=keyboard,
            parse_mode="HTML",
            disable_web_page_preview=True,
        )
        for part in followups:
            try:
                await thinking.reply(
                    part, parse_mode="HTML", disable_web_page_preview=True
                )
            except Exception:
                log.exception("failed to send spare excerpts")
                break
    except asyncio.CancelledError:
        log.info("search cancelled user=%s chat=%s", user_id, message.chat.id)
        await _abandon_search(thinking, stop, spinner, lang)
        spinner = None
        return
    except Exception:
        log.exception("failed to answer")
        await _stop_thinking(stop, spinner)
        spinner = None
        if thinking is not None:
            await thinking.edit_text(i18n.t(lang, "answer_failed"))
    finally:
        await _stop_thinking(stop, spinner)
        _untrack_in_flight(key, tracked)


async def _consume_pending_ask(message: Message) -> bool:
    """If this user was prompted by bare /ask, treat the message as the question."""
    if not _pending_ask_ready(message):
        return False
    text = (message.text or message.caption or "").strip()
    if not text:
        return False
    await _cancel_pending_ask(message, getattr(message, "bot", None))
    user_id = message.from_user.id if message.from_user else None
    await respond(message, text, await _search_chats_for(message.bot, user_id))
    return True


async def _consume_pending_review(message: Message) -> bool:
    """Optional review comment while a rating is in progress (reply to bot prompt)."""
    if message.bot is None:
        return False
    payload = await _pending_review_ready(message.bot, message)
    if payload is None or payload.get("rating") is None:
        return False
    if not message.reply_to_message:
        return False
    prompt_id = payload.get("prompt_message_id")
    if prompt_id is not None and message.reply_to_message.message_id != int(prompt_id):
        return False
    text = (message.text or message.caption or "").strip()
    if not text:
        return False
    payload["comment"] = text
    draft_id = payload.get("draft_id")
    key = _ask_key(message)
    lang = await _lang_for(message.from_user.id if message.from_user else None)
    query_id = int(payload["query_id"])
    rating = int(payload["rating"])
    confirm = await message.reply(
        i18n.t(lang, "rate_comment_received"),
        reply_markup=_review_submit_keyboard(lang, query_id, rating),
    )
    if key is not None and isinstance(confirm, Message):
        _set_review_field_if_same(key, draft_id, "confirm_message_id", confirm.message_id)
    return True


# --- Commands -------------------------------------------------------------

@dp.message(Command("start", "help"))
async def cmd_help(message: Message, bot: Bot) -> None:
    if not await _ensure_member(message, bot):
        return
    await _cancel_pending_ask(message, bot)
    await set_user_commands(bot, message.chat, message.from_user)
    lang = await _lang_for(message.from_user.id if message.from_user else None)
    text = i18n.t(lang, "help")
    if message.from_user and message.from_user.id in config.ADMIN_USER_IDS:
        text += i18n.t(lang, "help_admin")
    await message.reply(text)


@dp.message(Command("info"))
async def cmd_info(message: Message, bot: Bot) -> None:
    if not await _ensure_member(message, bot):
        return
    await _cancel_pending_ask(message, bot)
    lang = await _lang_for(message.from_user.id if message.from_user else None)
    s = await _db(db.stats, conn)
    await message.reply(
        format_info(last_update(), lang, stats=s),
        parse_mode="HTML",
        disable_web_page_preview=True,
    )


@dp.message(Command("settings"))
async def cmd_settings(message: Message, bot: Bot) -> None:
    if not await _ensure_member(message, bot):
        return
    await _cancel_pending_ask(message, bot)
    lang = await _lang_for(message.from_user.id if message.from_user else None)
    await message.reply(
        i18n.settings_text(lang),
        reply_markup=_settings_keyboard(lang),
        parse_mode="HTML",
    )


@dp.callback_query(F.data.regexp(r"^miss:[1-9][0-9]{0,17}$"))
async def report_wrong_source(query: CallbackQuery, bot: Bot) -> None:
    if not await _ensure_member_callback(query, bot):
        return
    user_id = query.from_user.id
    query_id = int(query.data.split(":")[1])
    recorded = await _db(db.report_wrong_source, conn, query_id, user_id)
    lang = await _lang_for(user_id)
    await query.answer(i18n.t(lang, "report_saved" if recorded else "report_unavailable"))


@dp.callback_query(F.data.regexp(r"^rate:[1-9][0-9]{0,17}$"))
async def rate_answer_open(query: CallbackQuery, bot: Bot) -> None:
    if not await _ensure_member_callback(query, bot):
        return
    if not isinstance(query.message, Message):
        return
    user_id = query.from_user.id
    data = query.data or ""
    query_id = int(data.split(":")[1])
    lang = await _lang_for(user_id)
    row = await _db(db.get_query_for_review, conn, query_id, user_id)
    if row is None:
        await query.answer(i18n.t(lang, "rate_unavailable"), show_alert=True)
        return
    wrong = reviews.wrong_source_eligible(row)
    _arm_pending_review(
        query.message, user_id=user_id, query_id=query_id, wrong_source=wrong
    )
    await query.message.edit_reply_markup(
        reply_markup=_rating_picker_keyboard(lang, query_id)
    )
    await query.answer(i18n.t(lang, "rate_prompt"))


@dp.callback_query(F.data.regexp(r"^rate:[1-9][0-9]{0,17}:[0-5]$"))
async def rate_answer_pick(query: CallbackQuery, bot: Bot) -> None:
    if not await _ensure_member_callback(query, bot):
        return
    if not isinstance(query.message, Message):
        return
    user_id = query.from_user.id
    data = query.data or ""
    _parts = data.split(":")
    query_id = int(_parts[1])
    rating = int(_parts[2])
    lang = await _lang_for(user_id)
    row = await _db(db.get_query_for_review, conn, query_id, user_id)
    if row is None:
        await query.answer(i18n.t(lang, "rate_unavailable"), show_alert=True)
        return
    wrong = reviews.wrong_source_eligible(row)
    key = (query.message.chat.id, user_id)
    _arm_pending_review(
        query.message,
        user_id=user_id,
        query_id=query_id,
        wrong_source=wrong,
        rating=rating,
    )
    armed = _pending_review.get(key)
    armed_id = None if armed is None else armed.get("draft_id")
    await query.message.edit_reply_markup(reply_markup=None)
    prompt_msg = await query.message.reply(
        i18n.t(lang, "rate_comment_prompt"),
        reply_markup=_review_submit_keyboard(lang, query_id, rating),
    )
    if isinstance(prompt_msg, Message) and armed_id is not None:
        _set_review_field_if_same(key, armed_id, "prompt_message_id", prompt_msg.message_id)
    await query.answer()


@dp.callback_query(F.data.regexp(r"^rev:cancel:[1-9][0-9]{0,17}$"))
async def rate_answer_cancel(query: CallbackQuery, bot: Bot) -> None:
    if not await _ensure_member_callback(query, bot):
        return
    if not isinstance(query.message, Message):
        return
    user_id = query.from_user.id
    data = query.data or ""
    query_id = int(data.split(":")[2])
    lang = await _lang_for(user_id)
    row = await _db(db.get_query_for_review, conn, query_id, user_id)
    if row is None:
        await query.answer(i18n.t(lang, "rate_unavailable"), show_alert=True)
        return
    key = (query.message.chat.id, user_id)
    payload = _pending_review.get(key)
    if payload is None or int(payload.get("query_id", -1)) != query_id:
        await query.answer(i18n.t(lang, "rate_unavailable"), show_alert=True)
        return
    if not _callback_matches_review_control(payload, query.message.message_id):
        await query.answer(i18n.t(lang, "rate_unavailable"), show_alert=True)
        return
    draft_id = payload.get("draft_id")
    await _restore_review_controls(bot, query.message.chat.id, user_id, payload)
    current = _pending_review.get(key)
    if current is not None and current.get("draft_id") == draft_id:
        _pending_review.pop(key, None)
    await query.answer()


@dp.callback_query(F.data.regexp(r"^rev:skip:[1-9][0-9]{0,17}:[0-5]$"))
async def rate_answer_skip_comment(query: CallbackQuery, bot: Bot) -> None:
    if not await _ensure_member_callback(query, bot):
        return
    user_id = query.from_user.id
    data = query.data or ""
    _parts = data.split(":")
    query_id = int(_parts[2])
    rating = int(_parts[3])
    lang = await _lang_for(user_id)
    if query.message is None:
        await query.answer(i18n.t(lang, "rate_unavailable"), show_alert=True)
        return
    key = (query.message.chat.id, user_id)
    payload = _pending_review.get(key)
    if not _review_draft_valid(payload, query_id=query_id, rating=rating):
        await query.answer(i18n.t(lang, "rate_unavailable"), show_alert=True)
        return
    assert payload is not None
    if not _callback_matches_review_control(payload, query.message.message_id):
        await query.answer(i18n.t(lang, "rate_unavailable"), show_alert=True)
        return
    payload["comment"] = None
    await query.answer(i18n.t(lang, "rate_skip_comment"))


@dp.callback_query(F.data.regexp(r"^rev:save:[1-9][0-9]{0,17}:[0-5]:[01]$"))
async def rate_answer_save(query: CallbackQuery, bot: Bot) -> None:
    if not await _ensure_member_callback(query, bot):
        return
    if not isinstance(query.message, Message):
        return
    user_id = query.from_user.id
    chat_id = query.message.chat.id
    data = query.data or ""
    _parts = data.split(":")
    query_id = int(_parts[2])
    rating = int(_parts[3])
    include_qa = _parts[4] == "1"
    lang = await _lang_for(user_id)
    key = (chat_id, user_id)
    payload = _pending_review.get(key)
    if not _review_draft_valid(payload, query_id=query_id, rating=rating):
        await query.answer(i18n.t(lang, "rate_unavailable"), show_alert=True)
        return
    assert payload is not None
    if not _callback_matches_review_control(payload, query.message.message_id):
        await query.answer(i18n.t(lang, "rate_unavailable"), show_alert=True)
        return
    finished = dict(payload)
    comment = payload.get("comment")
    if comment is not None:
        comment = str(comment).strip() or None
    ok = await _finalize_review(
        bot,
        user_id,
        chat_id,
        query_id,
        rating,
        include_qa,
        comment,
        finished_draft=finished,
    )
    await query.answer(
        i18n.t(lang, "rate_thanks" if ok else "rate_unavailable"),
        show_alert=not ok,
    )
    if ok:
        await _restore_review_controls(bot, chat_id, user_id, finished)


@dp.callback_query(F.data == "settings:toggle_lang")
async def settings_toggle_lang(query: CallbackQuery, bot: Bot) -> None:
    if not await _ensure_member_callback(query, bot):
        return
    user = query.from_user
    current = await _lang_for(user.id)
    lang = await _set_lang(user.id, i18n.next_ui_lang(current))
    if isinstance(query.message, Message):
        await set_user_commands(bot, query.message.chat, user)
    await query.answer(i18n.t(lang, "lang_set"))
    if isinstance(query.message, Message):
        await query.message.edit_text(
            i18n.settings_text(lang),
            reply_markup=_settings_keyboard(lang),
            parse_mode="HTML",
        )


@dp.message(Command("ask"))
async def cmd_ask(message: Message, command, bot: Bot) -> None:
    if not await _ensure_member(message, bot):
        return
    question = (command.args or "").strip()
    if question:
        await _cancel_pending_ask(message, bot)
        user_id = message.from_user.id if message.from_user else None
        await respond(message, question, await _search_chats_for(bot, user_id))
        return
    _arm_pending_ask(message)
    lang = await _lang_for(message.from_user.id if message.from_user else None)
    name = await _refresh_chat_title(bot, message)
    prompt = "ask_prompt_all" if (
        config.SEARCH_CHAT_SCOPE == "all" and len(_source_chat_ids()) > 1
    ) else "ask_prompt"
    await message.reply(
        i18n.t(lang, prompt, name=html.quote(name)),
        parse_mode="HTML",
    )


@dp.message(Command("cancel"))
async def cmd_cancel(message: Message, bot: Bot) -> None:
    if not await _ensure_member(message, bot):
        return
    lang = await _lang_for(message.from_user.id if message.from_user else None)
    key = _ask_key(message)
    had_pending = False
    n = 0
    if key is not None:
        had_pending = _pending_ask.pop(key, None) is not None
        had_pending = _pending_similar.pop(key, None) is not None or had_pending
        n = _cancel_in_flight(key)
        had_pending = await _release_pending_review(bot, key) or had_pending
    if n or had_pending:
        await message.reply(i18n.t(lang, "search_cancelled"))
    else:
        await message.reply(i18n.t(lang, "nothing_to_cancel"))


async def _sync_ichbin(sender_id: int | None = None) -> None:
    """Refresh #ichbin profiles. Encode stays off the SQLite lock."""
    async with _ichbin_lock:
        try:
            jobs, delete_ids = await _db(ichbin.plan_sync, conn, sender_id=sender_id)
            embed_jobs = [job for job in jobs if job.embed]
            vecs = None
            if embed_jobs:
                vecs = await _embed(embed.encode_passages, [job.text for job in embed_jobs])
            stats = await _db(ichbin.apply_sync, conn, jobs, vecs, delete_ids)
        except Exception:
            log.exception("ichbin sync failed")
            return
    if stats["written"] or stats["deleted"]:
        log.info(
            "ichbin profiles written=%s embedded=%s removed=%s",
            stats["written"],
            stats["embedded"],
            stats["deleted"],
        )


async def _send_similar(message: Message, sender_id: int) -> None:
    lang = await _lang_for(message.from_user.id if message.from_user else None)
    try:
        rec = await _db(ichbin.recommend, conn, sender_id)
    except Exception:
        log.exception("similar lookup failed")
        await message.reply(i18n.t(lang, "similar_failed"))
        return
    if rec is None:
        name = await _db(ichbin.display_name, conn, sender_id)
        await message.reply(
            i18n.t(lang, "similar_no_intro", name=html.quote(name)),
            parse_mode="HTML",
        )
        return
    text = ichbin.format_similar(lang, rec)
    for part in telegram_chunks(text):
        await message.reply(part, parse_mode="HTML", disable_web_page_preview=True)


async def _reply_similar_query(message: Message, raw: str) -> None:
    lang = await _lang_for(message.from_user.id if message.from_user else None)
    kind, sender_id, handle = await _db(ichbin.resolve_username, conn, raw)
    if kind == "unknown":
        await message.reply(
            i18n.t(lang, "similar_unknown", username=html.quote(handle or "")),
            parse_mode="HTML",
        )
        return
    if kind != "ok" or sender_id is None:
        await message.reply(i18n.t(lang, "similar_usage"))
        return
    await _send_similar(message, sender_id)


async def _consume_pending_similar(message: Message) -> bool:
    """If /similar_people is waiting, the next message is an @username or a forward."""
    if not _pending_similar_ready(message):
        return False
    key = _ask_key(message)
    if key is not None:
        _pending_similar.pop(key, None)
    lang = await _lang_for(message.from_user.id if message.from_user else None)
    kind, sender_id = ichbin.forward_sender(message.forward_origin)
    if kind == "user" and sender_id is not None:
        user = getattr(message.forward_origin, "sender_user", None)
        name = people.name_from_user(user)
        if name:
            await _db(
                _record_person,
                sender_id,
                name,
                getattr(user, "username", None),
                "live",
            )
        await _send_similar(message, sender_id)
        return True
    if kind == "hidden":
        await message.reply(i18n.t(lang, "similar_hidden"))
        return True
    if kind == "other":
        await message.reply(i18n.t(lang, "similar_not_person"))
        return True
    text = (message.text or message.caption or "").strip()
    if not text:
        await message.reply(i18n.t(lang, "similar_usage"))
        return True
    await _reply_similar_query(message, text)
    return True


@dp.message(Command("similar_people"))
async def cmd_similar(message: Message, command, bot: Bot) -> None:
    if not await _ensure_member(message, bot):
        return
    await _cancel_pending_ask(message, bot)
    arg = (command.args or "").strip()
    if not arg:
        _arm_pending_similar(message)
        lang = await _lang_for(message.from_user.id if message.from_user else None)
        await message.reply(i18n.t(lang, "similar_prompt"))
        return
    await _reply_similar_query(message, arg)


@dp.message(Command("stats"))
async def cmd_stats(message: Message, command, bot: Bot) -> None:
    if not await _ensure_member(message, bot):
        return
    await _cancel_pending_ask(message, bot)
    lang = await _lang_for(message.from_user.id if message.from_user else None)
    if not message.from_user or message.from_user.id not in config.ADMIN_USER_IDS:
        await message.reply(i18n.t(lang, "admins_only"))
        return
    try:
        band = parse_stats_df_args(command.args)
    except ValueError:
        await message.reply(i18n.t(lang, "stats_usage"))
        return
    if band is not None:
        lo, hi = band
        n, terms, match_count = await _db(retrieve.term_df_band, conn, lo, hi)
        text = format_term_df(n, lo, hi, terms, match_count, lang)
        for part in telegram_chunks(text):
            await message.reply(part)
        return
    s = await _db(db.stats, conn)
    s["user_in_use"] = _non_admin_in_flight()
    await message.reply(format_stats(s, lang, questions=True))


@dp.message(Command("reviews"))
async def cmd_reviews(message: Message, command, bot: Bot) -> None:
    if not await _ensure_member(message, bot):
        return
    await _cancel_pending_ask(message, bot)
    lang = await _lang_for(message.from_user.id if message.from_user else None)
    if not message.from_user or message.from_user.id not in config.ADMIN_USER_IDS:
        await message.reply(i18n.t(lang, "admins_only"))
        return
    try:
        limit = reviews.parse_reviews_limit(command.args)
    except ValueError:
        await message.reply(i18n.t(lang, "reviews_usage"))
        return
    rows = await _db(db.list_reviews, conn, limit=limit)
    total = await _db(db.review_count, conn)
    admin_id = message.from_user.id
    show_qa: list[bool] = []
    for row in rows:
        show_qa.append(
            await _sources_visible_to(
                bot, admin_id, reviews.source_chat_ids(row["chat_ids"])
            )
        )
    text = reviews.format_reviews_list(lang, rows, total=total, show_qa=show_qa)
    if message.chat.type != ChatType.PRIVATE:
        delivered = True
        for part in telegram_chunks(text):
            if not await _dm_admin(bot, admin_id, part):
                delivered = False
                break
        if delivered:
            await message.reply(i18n.t(lang, "reviews_sent_private"))
        else:
            await message.reply(i18n.t(lang, "reviews_dm_failed"))
        return
    for part in telegram_chunks(text):
        await message.reply(part)


@dp.message(Command("reindex"))
async def cmd_reindex(message: Message, command, bot: Bot) -> None:
    if not await _ensure_member(message, bot):
        return
    await _cancel_pending_ask(message, bot)
    lang = await _lang_for(message.from_user.id if message.from_user else None)
    if message.from_user.id not in config.ADMIN_USER_IDS:
        await message.reply(i18n.t(lang, "admins_only"))
        return
    chat_ids = _source_chat_ids()
    full = (command.args or "").strip().lower() == "full"
    head_key = "reindex_full" if full else "reindex_recent"
    head = i18n.t(lang, head_key)
    started = time.monotonic()
    state: dict = {"done": 0, "total": None}
    stop = asyncio.Event()
    status = await message.reply(
        _progress_html(head, 0, i18n.fmt_elapsed(0)),
        parse_mode="HTML",
    )
    ticker = asyncio.create_task(
        _spin_progress(
            status,
            stop,
            started,
            lambda: head,
            lambda: i18n.reindex_pct(int(state.get("done") or 0), state.get("total")),
        )
    )
    done = i18n.t(lang, "reindex_failed")
    try:
        if full:
            result = await index_chats(chat_ids, full=True, progress=state, refresh_faq=True)
        else:
            result = await index_chats(
                chat_ids,
                lookback=config.UPDATE_LOOKBACK_DAYS,
                progress=state,
                refresh_faq=True,
            )
        done = i18n.t(
            lang,
            "reindex_done",
            windows=result["windows"],
            chats=result["chats"],
            elapsed=i18n.fmt_elapsed(time.monotonic() - started),
        )
    except Exception:
        log.exception("reindex failed")
    finally:
        await _stop_thinking(stop, ticker)
    try:
        await status.edit_text(done)
    except Exception:
        await message.reply(done)


def _resolve_html(lang: str, key: str, *, last_name: str = "", **kwargs) -> str:
    """Resolve status HTML. Names are quoted so emoji survive and markup in a name cannot break parse_mode."""
    text = i18n.t(lang, key, **kwargs)
    if last_name:
        text += "\n" + i18n.t(lang, "resolve_last", last=html.quote(last_name))
    return text


def _resolve_snapshot() -> dict:
    return {
        "done": int(_resolve_progress.get("done") or 0),
        "missed": int(_resolve_progress.get("missed") or 0),
        "failed": int(_resolve_progress.get("failed") or 0),
        "pending": int(_resolve_progress.get("pending") or 0),
    }


async def _edit_resolve_status(msg: Message, html_text: str) -> None:
    try:
        await msg.edit_text(html_text, parse_mode="HTML")
    except TelegramBadRequest:
        pass
    except Exception:
        log.debug("resolve status edit failed", exc_info=True)


async def _resolve_one(bot: Bot, chat_ids: int | list[int], uid: int) -> tuple[str, str]:
    """Look up one member across chats. Returns (ok|miss|error|pause, name).

    Tries each chat the sender posted in before recording a global miss.
    """
    chats = [chat_ids] if isinstance(chat_ids, int) else list(chat_ids)
    last_miss_reason = "left"
    saw_error = False
    for chat_id in chats:
        while True:
            try:
                member = await bot.get_chat_member(chat_id, uid)
                user = member.user
                name = people.name_from_user(user)
                if not name:
                    last_miss_reason = "left"
                    break
                await _db(_record_person, uid, name, user.username, "api")
                return "ok", name
            except TelegramRetryAfter as e:
                wait = max(float(getattr(e, "retry_after", 1) or 1), 1.0) + 0.25
                if wait > config.RESOLVE_MAX_FLOOD_WAIT:
                    _resolve_progress["pause_wait"] = int(wait)
                    log.warning("resolve: flood wait %.0fs too long; pausing", wait)
                    return "pause", ""
                log.info("resolve: flood wait %.1fs (user %s chat %s)", wait, uid, chat_id)
                await asyncio.sleep(wait)
            except (TelegramBadRequest, TelegramForbiddenError) as e:
                last_miss_reason = people.miss_reason_from_error(str(e))
                break
            except Exception:
                log.warning("resolve: lookup failed user=%s chat=%s", uid, chat_id, exc_info=True)
                saw_error = True
                break
    if saw_error:
        return "error", ""
    await _db(_mark_miss, uid, last_miss_reason)
    return "miss", ""


async def _resolve_job(
    bot: Bot,
    lookups: list[tuple[int, list[int]]],
    status_msg: Message,
    lang: str,
) -> None:
    done = missed = failed = 0
    pending = len(lookups)
    last_name = ""
    last_edit = 0.0
    paused = False
    _resolve_progress.update(done=0, missed=0, failed=0, pending=pending, last_name="")

    async def publish(key: str, **extra) -> None:
        await _edit_resolve_status(
            status_msg,
            _resolve_html(lang, key, last_name=last_name, **extra),
        )

    try:
        for i, (uid, chat_ids) in enumerate(lookups):
            outcome, name = await _resolve_one(bot, chat_ids, uid)
            if outcome == "pause":
                paused = True
                pending = len(lookups) - i
                _resolve_progress["pending"] = pending
                wait = int(_resolve_progress.get("pause_wait") or 0)
                await publish("resolve_paused", wait=wait, done=done, pending=pending)
                return
            if outcome == "ok":
                done += 1
                last_name = name
            elif outcome == "miss":
                missed += 1
            else:
                failed += 1
            pending = len(lookups) - i - 1
            _resolve_progress.update(
                done=done, missed=missed, failed=failed, pending=pending, last_name=last_name
            )
            now = time.monotonic()
            if (i + 1) % _RESOLVE_PROGRESS_EVERY == 0 or now - last_edit >= 15:
                await publish("resolve_progress", done=done, missed=missed, pending=pending)
                last_edit = now
            await asyncio.sleep(config.RESOLVE_DELAY_SECONDS)
        await publish("resolve_done", done=done, missed=missed, failed=failed, pending=pending)
    except asyncio.CancelledError:
        _resolve_progress.update(done=done, missed=missed, failed=failed, pending=pending)
        await publish("resolve_stopped", done=done, missed=missed, pending=pending)
        raise
    finally:
        log.info(
            "resolve finished chats=%s named=%s missed=%s failed=%s pending=%s paused=%s",
            _source_chat_ids(), done, missed, failed, pending, paused,
        )


@dp.message(Command("resolve"))
async def cmd_resolve(message: Message, command, bot: Bot) -> None:
    """Background getChatMember backfill. Resumes across runs; honours flood waits.

    Only people the API can see get a name (current members if the bot is an
    admin). Anyone who left is remembered as a miss and skipped next time.
    """
    if not await _ensure_member(message, bot):
        return
    await _cancel_pending_ask(message, bot)
    lang = await _lang_for(message.from_user.id if message.from_user else None)
    if not message.from_user or message.from_user.id not in config.ADMIN_USER_IDS:
        await message.reply(i18n.t(lang, "admins_only"))
        return

    global _resolve_task
    arg = (command.args or "").strip().lower()
    if arg not in ("", "continue", "retry", "full", "stop", "cancel"):
        await message.reply(i18n.t(lang, "resolve_usage"))
        return

    chat_ids = _source_chat_ids()
    async with _resolve_lock:
        running = _resolve_task is not None and not _resolve_task.done()
        if arg in ("stop", "cancel"):
            if running:
                _resolve_task.cancel()
            else:
                await message.reply(i18n.t(lang, "nothing_to_cancel"))
            return
        if running:
            snap = _resolve_snapshot()
            last = str(_resolve_progress.get("last_name") or "")
            await message.reply(
                _resolve_html(lang, "resolve_running", last_name=last, **snap),
                parse_mode="HTML",
            )
            return

        retry = arg in ("retry", "full")
        lookups = await _db(people.pending_lookups, conn, chat_ids, retry)
        if not lookups:
            stats = await _db(people.lookup_stats, conn, chat_ids)
            await message.reply(
                i18n.t(lang, "resolve_none", resolved=stats["resolved"], missed=stats["missed"]),
                parse_mode="HTML",
            )
            return

        status_msg = await message.reply(
            i18n.t(lang, "resolve_start", n=len(lookups)),
            parse_mode="HTML",
        )
        _resolve_task = asyncio.create_task(_resolve_job(bot, lookups, status_msg, lang))


async def _who_via_get_chat(bot: Bot, uid: int) -> str:
    """Fallback when getChatMember cannot see the user (left, or never in the group)."""
    try:
        chat = await bot.get_chat(uid)
    except (TelegramBadRequest, TelegramForbiddenError):
        return ""
    except Exception:
        log.debug("who: getChat failed user=%s", uid, exc_info=True)
        return ""
    name = people.name_from_user(chat)
    if not name:
        return ""
    await _db(_record_person, uid, name, getattr(chat, "username", None), "api")
    return name


@dp.message(Command("who"))
async def cmd_who(message: Message, command, bot: Bot) -> None:
    """Admin: look up a display name / @username from a telegram id (or User N)."""
    if not await _ensure_member(message, bot):
        return
    await _cancel_pending_ask(message, bot)
    lang = await _lang_for(message.from_user.id if message.from_user else None)
    if not message.from_user or message.from_user.id not in config.ADMIN_USER_IDS:
        await message.reply(i18n.t(lang, "admins_only"))
        return

    arg = (command.args or "").strip()
    sender_id: int | None = None
    if arg:
        parsed = people.parse_who_arg(arg)
        if parsed is None:
            await message.reply(i18n.t(lang, "who_usage"))
            return
        kind, value = parsed
        if kind == "alias":
            sender_id = await _db(people.sender_id_for_alias, conn, value)
            if sender_id is None:
                await message.reply(i18n.t(lang, "who_alias_not_found", n=value))
                return
        else:
            sender_id = value
    else:
        reply = message.reply_to_message
        user = reply.from_user if reply is not None else None
        if user is None:
            await message.reply(i18n.t(lang, "who_usage"))
            return
        sender_id = user.id
        name = people.name_from_user(user)
        if name:
            await _db(_record_person, sender_id, name, user.username, "live")

    info = await _db(people.whois, conn, sender_id)
    if not info.get("display_name"):
        outcome, _name = await _resolve_one(bot, _source_chat_ids(), sender_id)
        if outcome != "ok":
            await _who_via_get_chat(bot, sender_id)
        info = await _db(people.whois, conn, sender_id)

    if not people.who_has_local_info(info):
        await message.reply(i18n.t(lang, "who_not_found", id=sender_id))
        return
    await message.reply(people.format_who(lang, info), parse_mode="HTML")


# --- Group messages -------------------------------------------------------

async def _mentions_bot(message: Message, bot: Bot) -> bool:
    me = await bot.me()
    reply = message.reply_to_message
    if reply and reply.from_user and reply.from_user.id == me.id:
        return True
    if not me.username:
        return False
    text = message.text or message.caption or ""
    return f"@{me.username}".lower() in text.lower()


async def _ingest_group_message(message: Message, *, edited: bool = False) -> None:
    text = message.text or message.caption
    if not text:
        return

    if message.chat.title:
        _remember_chat_title(message.chat.id, message.chat.title)

    # Always ingest, so history keeps growing whether or not we're addressed.
    await _db(
        live.add_message,
        conn,
        message.chat.id,
        message.message_id,
        people.name_from_user(message.from_user) or "Unknown",
        message.from_user.id if message.from_user else None,
        int(message.date.timestamp()),
        text,
        message.reply_to_message.message_id if message.reply_to_message else None,
    )
    # The sender's own full name is their real public name — record it so it
    # overrides any private export label on the next reindex.
    if message.from_user:
        u = message.from_user
        await _db(_record_person, u.id, people.name_from_user(u), u.username)
    sender_id = message.from_user.id if message.from_user else None
    if sender_id is not None and ichbin.corpus_includes(message.chat.id):
        tagged = ichbin.has_tag(text)
        if tagged or (edited and await _db(ichbin.has_profile, conn, sender_id)):
            asyncio.create_task(_sync_ichbin(sender_id))
    if edited:
        asyncio.create_task(_background_index(message.chat.id, force=True))
    else:
        pending = await _db(live.pending_count, conn, message.chat.id)
        if pending >= config.LIVE_REINDEX_EVERY:
            asyncio.create_task(_background_index(message.chat.id))


@dp.message(F.chat.type.in_({ChatType.GROUP, ChatType.SUPERGROUP}))
async def on_group_message(message: Message, bot: Bot) -> None:
    if not _is_source_chat(message.chat.id):
        return
    text = message.text or message.caption
    if not text:
        return

    await _ingest_group_message(message)

    if not _is_main_chat(message.chat.id):
        return

    if await _consume_pending_similar(message):
        return

    if await _consume_pending_review(message):
        return

    if await _consume_pending_ask(message):
        return

    if await _mentions_bot(message, bot):
        me = await bot.me()
        reply = message.reply_to_message
        question = followup.question_from_mention(
            text,
            me.username or "",
            reply_text=(reply.text or reply.caption) if reply else None,
            reply_from_bot=bool(
                reply and reply.from_user and reply.from_user.id == me.id
            ),
        )
        user_id = message.from_user.id if message.from_user else None
        await respond(message, question, await _search_chats_for(bot, user_id))


@dp.edited_message(F.chat.type.in_({ChatType.GROUP, ChatType.SUPERGROUP}))
async def on_group_edit(message: Message) -> None:
    if not _is_source_chat(message.chat.id):
        return
    await _ingest_group_message(message, edited=True)


# --- Direct messages ------------------------------------------------------

@dp.message(F.chat.type == ChatType.PRIVATE)
async def on_private_message(message: Message, bot: Bot) -> None:
    if _pending_similar_ready(message):
        if not await _ensure_member(message, bot):
            return
        if await _consume_pending_similar(message):
            return
    if not message.text:
        return
    if not await _ensure_member(message, bot):
        return
    if await _consume_pending_review(message):
        return
    if await _consume_pending_ask(message):
        return
    user_id = message.from_user.id if message.from_user else None
    await respond(message, message.text, await _search_chats_for(bot, user_id))


async def _dm_admin(bot: Bot, uid: int, text: str) -> bool:
    """DM one admin. Returns True if Telegram accepted the message."""
    try:
        await bot.send_message(uid, text)
        return True
    except TelegramForbiddenError:
        log.warning(
            "admin %s has not started a chat with the bot; cannot deliver notification",
            uid,
        )
        return False
    except Exception:
        log.warning("failed to notify admin %s", uid, exc_info=True)
        return False


async def _notify_admins(bot: Bot, text: str) -> None:
    for uid in sorted(config.ADMIN_USER_IDS):
        await _dm_admin(bot, uid, text)


async def _flush_review_notifications(bot: Bot) -> None:
    """Deliver review notifications still marked unsent. Safe to repeat."""
    await _db(
        db.discard_review_notifications_not_in_admins,
        conn,
        set(config.ADMIN_USER_IDS),
    )
    pending = await _db(db.pending_review_notifications, conn)
    for note in pending:
        note_id = int(note["id"])
        snap_admin_id = int(note["admin_id"])
        if snap_admin_id not in config.ADMIN_USER_IDS:
            await _db(db.discard_review_notification, conn, note_id)
            continue
        fresh = await _db(db.get_pending_review_notification, conn, note_id)
        if fresh is None or not db.review_notification_matches_review(fresh):
            if fresh is not None:
                await _db(db.discard_review_notification, conn, note_id)
            continue
        admin_id = int(fresh["admin_id"])
        if admin_id != snap_admin_id or admin_id not in config.ADMIN_USER_IDS:
            await _db(db.discard_review_notification, conn, note_id)
            continue
        lang = await _lang_for(int(fresh["user_id"]))
        visible = await _sources_visible_to(
            bot, admin_id, reviews.source_chat_ids(fresh["chat_ids"])
        )
        text = reviews.format_admin_dm(
            lang,
            query_id=int(fresh["query_id"]),
            user_id=int(fresh["user_id"]),
            question=fresh["question"],
            answer=fresh["answer"],
            rating=int(fresh["rating"]),
            comment=fresh["comment"],
            include_qa=bool(int(fresh["include_qa"])),
            hide_source=not visible,
        )
        if await _dm_admin(bot, admin_id, text):
            await _db(
                db.try_mark_review_notification_sent,
                conn,
                note_id=note_id,
                review_id=int(fresh["review_id"]),
                admin_id=admin_id,
                fingerprint=str(fresh["fingerprint"]),
                review_ts=int(fresh["review_ts"]),
            )


async def _notify_status(bot: Bot, key: str, **kwargs) -> None:
    for uid in sorted(config.ADMIN_USER_IDS):
        lang = await _lang_for(uid)
        await _dm_admin(bot, uid, i18n.t(lang, key, **kwargs))


async def _background_flush_review_notifications(bot: Bot) -> None:
    try:
        await _flush_review_notifications(bot)
    except Exception:
        log.exception("background review notification flush failed")


async def _on_startup(bot: Bot) -> None:
    log.info("bot is starting")
    await _db(index.warn_stale_embeddings, conn)
    asyncio.create_task(_background_flush_review_notifications(bot))
    await _notify_status(bot, "bot_starting")
    loop = asyncio.get_running_loop()
    loop.set_exception_handler(logconfig.asyncio_handler)
    await _align_export_chat_ids()
    await _refresh_source_titles(bot)
    title = _chat_titles.get(_configured_chat(), str(_configured_chat()))
    for cid in _source_chat_ids():
        log.info("configured chat %s (%s)", cid, _chat_titles.get(cid, cid))
    _admin_errors.attach(loop, lambda text: _notify_admins(bot, text))
    try:
        await bot.set_my_commands(
            commands_for_user(i18n.DEFAULT_LANG, user_id=0),
            scope=BotCommandScopeDefault(),
        )
    except Exception:
        log.warning("Could not set default commands", exc_info=True)
    for admin_id in config.ADMIN_USER_IDS:
        lang = await _lang_for(admin_id)
        try:
            scope = BotCommandScopeChat(chat_id=admin_id)
            await bot.delete_my_commands(scope=scope)
            await bot.set_my_commands(commands_for_user(lang, admin_id), scope=scope)
        except Exception:
            log.warning("Could not set admin commands for user %s", admin_id, exc_info=True)
    log.info("warming embedding model (%s threads)", config.EMBED_THREADS)
    try:
        await asyncio.to_thread(embed.warmup)
        log.info("embedding model ready")
    except Exception:
        log.exception("embedding warmup failed; the first search will load the model")
    if config.RERANK:
        log.info("warming cross-encoder (%s)", config.RERANK_MODEL)
        try:
            from . import rerank

            await asyncio.to_thread(rerank.warmup)
            log.info("cross-encoder ready")
        except Exception:
            log.exception("cross-encoder warmup failed; search will keep fusion order")
    asyncio.create_task(_sync_ichbin())
    s = db.stats(conn)
    _seed_typical_ask(s)
    log.info("bot is up; database %s: %s", config.DB_PATH, s)
    for uid in sorted(config.ADMIN_USER_IDS):
        lang = await _lang_for(uid)
        text = i18n.t(
            lang,
            "bot_up",
            db=config.DB_PATH,
            messages=s["messages"],
            windows=s["windows"],
            span=_span_lines(s, lang),
            latency=format_latency(s, lang),
            title=title,
            chat_id=_configured_chat(),
        )
        extras = [
            f"{_chat_titles.get(cid, cid)} (`{cid}`)"
            for cid in _source_chat_ids()
            if cid != _configured_chat()
        ]
        if extras:
            text += i18n.t(lang, "bot_up_more", chats=", ".join(extras))
        await _dm_admin(bot, uid, text)


async def _on_shutdown(bot: Bot) -> None:
    log.info("bot is down")
    task = _resolve_task
    if task is not None and not task.done():
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    await _notify_status(bot, "bot_down")
    _admin_errors.detach()
    await _db(db.checkpoint, conn)


dp.startup.register(_on_startup)
dp.shutdown.register(_on_shutdown)


# Long-poll getUpdates holds a TCP socket to api.telegram.org. Telegram, Docker
# NAT, and broken IPv6 routes all drop that socket; aiohttp then raises
# ClientOSError 104 (connection reset). aiogram already retries; we just need a
# fresh connector and to stop treating the blip as an application error.
_POLL_TIMEOUT = 20
_SESSION_TIMEOUT = 70.0


class TelegramNetworkGuard(BaseRequestMiddleware):
    """Drop a dead aiohttp session after a reset so the next call opens a new socket.

    getUpdates is retried by the dispatcher; other methods get one extra attempt.
    """

    async def __call__(
        self,
        make_request: NextRequestMiddlewareType[TelegramType],
        bot: Bot,
        method: TelegramMethod[TelegramType],
    ):
        try:
            return await make_request(bot, method)
        except TelegramNetworkError:
            session = bot.session
            if hasattr(session, "_should_reset_connector"):
                session._should_reset_connector = True
            if getattr(method, "__api_method__", "") == "getUpdates":
                raise
            log.warning(
                "Telegram %s: connection dropped; retrying once",
                type(method).__name__,
            )
            return await make_request(bot, method)


def _telegram_session() -> AiohttpSession:
    session = AiohttpSession(timeout=_SESSION_TIMEOUT)
    # Telegram's IPv6 is a common source of getUpdates resets; stay on IPv4.
    session._connector_init["family"] = socket.AF_INET
    # Recycle idle sockets before typical Docker/NAT timeouts (~30–60s).
    session._connector_init["keepalive_timeout"] = 20
    session.middleware(TelegramNetworkGuard())
    return session


async def main() -> None:
    if not config.TELEGRAM_BOT_TOKEN:
        raise SystemExit("set TELEGRAM_BOT_TOKEN (see .env.example)")
    if config.TELEGRAM_CHAT_ID is None:
        raise SystemExit("set TELEGRAM_CHAT_ID (the supergroup's Bot API id, see .env.example)")
    bot = Bot(config.TELEGRAM_BOT_TOKEN, session=_telegram_session())
    log.info("starting polling")
    asyncio.create_task(_periodic_lookback())
    await dp.start_polling(bot, polling_timeout=_POLL_TIMEOUT)


if __name__ == "__main__":
    asyncio.run(main())
