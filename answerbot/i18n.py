"""User-facing strings. Default UI language is Russian; /settings toggles EN."""

from __future__ import annotations

import random

DEFAULT_LANG = "ru"
SUPPORTED_LANGS: tuple[str, ...] = ("ru", "en")
LANG_NATIVE_NAME: dict[str, str] = {
    "ru": "Русский",
    "en": "English",
}
ADMIN_COMMANDS = frozenset({"stats", "reindex", "resolve", "who", "reviews"})

COMMAND_SPECS: dict[str, list[tuple[str, str]]] = {
    "ru": [
        ("ask", "Задать вопрос"),
        ("cancel", "Отменить поиск"),
        ("similar_people", "Похожие люди по #ichbin"),
        ("settings", "⚙️ Настройки"),
        ("stats", "Индекс и вопросы"),
        ("reviews", "Оценки ответов"),
        ("reindex", "Обновить индекс"),
        ("resolve", "Имена участников"),
        ("who", "Имя по id"),
        ("info", "ℹ️ О боте"),
        ("help", "Как пользоваться ботом"),
    ],
    "en": [
        ("ask", "Ask a question"),
        ("cancel", "Stop the current search"),
        ("similar_people", "Similar people by #ichbin"),
        ("settings", "⚙️ Settings"),
        ("stats", "Index and questions"),
        ("reviews", "Answer ratings"),
        ("reindex", "Rebuild recent index"),
        ("resolve", "Fix member names"),
        ("who", "Name from user id"),
        ("info", "ℹ️ About the bot"),
        ("help", "How to use the bot"),
    ],
}

T: dict[str, dict[str, str]] = {
    "en": {
        "not_member": "You're not a member of the group this bot serves.",
        "help": (
            "I answer questions from the chat history I index and from the community FAQ.\n"
            "In the main group, @mention me (or reply to a question with @mention), "
            "reply to my messages, or /ask. In DM, just ask.\n"
            "Commands: /ask, /ask <question>, /cancel, /similar_people, /settings, /info"
        ),
        "help_admin": (
            "\nAdmins: /stats, /stats <a> <b> (terms in a–b% of messages), "
            "/reviews, /reviews <n>, "
            "/reindex (recent), /reindex full, "
            "/resolve (names; retry/stop), /who <id>"
        ),
        "ask_empty": "Ask me a question about this chat's history or the FAQ.",
        "ask_prompt": "What is your question on the chat {name}?",
        "ask_prompt_all": "What is your question on {name} and the other indexed chats?",
        "search_cancelled": "Search cancelled.",
        "nothing_to_cancel": "Nothing to cancel.",
        "cooldown": "Wait {wait} before asking again.",
        "quota_user": "Hourly limit reached. Try again in {wait}.",
        "quota_global": "The bot's hourly limit is reached. Try again in {wait}.",
        "wait_seconds": "{n}s",
        "wait_minutes": "{n} min",
        "answer_failed": "Something went wrong answering that.",
        "go_to_first": "Go to the first message",
        "go_to_faq": "Open the FAQ article",
        "sources": "Sources",
        "wrong_source": "Wrong source",
        "report_saved": "Wrong source reported.",
        "report_unavailable": "Only the asker can report a logged answer.",
        "rate_answer": "Rate answer",
        "rate_prompt": "How helpful was this answer? (0–5)",
        "rate_comment_prompt": (
            "Optional: reply with a comment for the admins. "
            "Your comment is sent to them. By default the question and answer are included too."
        ),
        "rate_comment_received": "Comment saved — tap Submit when you're ready.",
        "rate_submit": "Submit review",
        "rate_submit_no_qa": "Submit without Q&A",
        "rate_skip_comment": "Skip comment",
        "rate_cancel": "Cancel",
        "rate_thanks": "Thanks, your review was saved.",
        "rate_unavailable": "Only the person who asked can rate this answer.",
        "review_admin_dm_header": "Answer review #{query_id} · rating {rating}/5 · user {user_id}",
        "review_admin_dm_comment": "Comment: {comment}",
        "review_admin_dm_qa": "Q: {question}\n\nA: {answer}",
        "review_admin_dm_no_qa": "(Question and answer omitted from this notification — see /reviews.)",
        "review_source_hidden": (
            "Question and answer hidden: this review draws on a chat you are not in."
        ),
        "reviews_empty": "No answer reviews yet.",
        "reviews_header": "Reviews ({shown} shown, {total} total)",
        "reviews_usage": "Usage: /reviews or /reviews <limit>",
        "reviews_sent_private": "Review list sent to you in private chat.",
        "reviews_dm_failed": (
            "Could not DM the review list. Open a private chat with the bot "
            "(/start) and run /reviews again."
        ),
        "reviews_notify_full": "admin DM: full Q&A",
        "reviews_notify_rating_only": "admin DM: rating only",
        "reviews_row_header": "#{review_id} · {ts} · user {user_id} · ★{rating} · {flag}",
        "reviews_row_question": "Q: {question}",
        "reviews_row_answer": "A: {answer}",
        "reviews_row_comment": "Comment: {comment}",
        "extra_excerpts": "Also retrieved, not used for the answer ({n})",
        "admins_only": "Admins only.",
        "reindex_full": "Full reindex…",
        "reindex_recent": "Updating recent history…",
        "reindex_done": "Done: {windows} windows across {chats} chat(s) in {elapsed}.",
        "reindex_failed": "Something went wrong updating the index.",
        "resolve_start": (
            "Resolving <b>{n}</b> people in the background — Telegram rate-limits "
            "lookups, so this can take a while.\n"
            "/resolve — status · /resolve stop — pause · /resolve retry — try skipped people again"
        ),
        "resolve_running": (
            "Already running: <b>{done}</b> named, <b>{missed}</b> not in the group, "
            "<b>{pending}</b> left to try."
        ),
        "resolve_progress": (
            "Resolve: <b>{done}</b> named, <b>{missed}</b> not in the group, "
            "<b>{pending}</b> remaining…"
        ),
        "resolve_last": "Last: {last}",
        "resolve_done": (
            "Finished: <b>{done}</b> named, <b>{missed}</b> not in the group, "
            "<b>{failed}</b> errors. Still pending: <b>{pending}</b>.\n"
            "Run /reindex to rewrite history with new names. "
            "/resolve continues; /resolve retry tries skipped people again."
        ),
        "resolve_none": (
            "Nothing to look up. Named: <b>{resolved}</b>. "
            "Skipped (left / not found): <b>{missed}</b>. "
            "/resolve retry to try skipped people again."
        ),
        "resolve_stopped": (
            "Paused. <b>{done}</b> named, <b>{missed}</b> not in the group, "
            "<b>{pending}</b> remaining. /resolve to continue."
        ),
        "resolve_paused": (
            "Telegram asked to wait {wait}s — pausing so we don't burn the quota.\n"
            "<b>{done}</b> named so far, <b>{pending}</b> remaining. /resolve to continue."
        ),
        "resolve_usage": "Usage: /resolve, /resolve retry, /resolve stop",
        "who_usage": "Usage: /who <user_id> — or reply to a message with /who",
        "who_not_found": "No name for id {id}.",
        "who_alias_not_found": "No person for User {n}.",
        "who_id": "id: <code>{id}</code>",
        "who_name": "name: {name}",
        "who_username": "username: @{username}",
        "who_alias": "alias: User {n}",
        "who_export": "export label: {name}",
        "who_source": "source: {source}",
        "who_messages": "messages: {n}",
        "stats": (
            "messages: {messages}\nwindows: {windows}\n"
            "embedded: {embedded}\nchats: {chats}"
        ),
        "stats_span": "\nfirst: {first}\nlast: {last}",
        "stats_queries": (
            "\n\nquestions:\n"
            "last day: {day} (admin: {day_admin}, others: {day_other})\n"
            "last week: {week} (admin: {week_admin}, others: {week_other})\n"
            "last month: {month} (admin: {month_admin}, others: {month_other})"
        ),
        "stats_latency": (
            "\n\nask time:\n"
            "last day: {day}\n"
            "last week: {week}\n"
            "last month: {month}"
        ),
        "stats_search_latency": (
            "\n\ndatabase search:\n"
            "last day: {day}\n"
            "last week: {week}\n"
            "last month: {month}"
        ),
        "stats_llm_latency": (
            "\n\nLLM request:\n"
            "last day: {day}\n"
            "last week: {week}\n"
            "last month: {month}"
        ),
        "stats_latency_range": "{median} ± {std} (min {min} / max {max})",
        "stats_latency_mean": "{mean} ± {std}",
        "stats_latency_none": "n/a",
        "stats_last_user": "\nlast used by others: {when}",
        "stats_last_user_now": "in use now",
        "stats_last_user_never": "never",
        "stats_usage": (
            "Usage: /stats — or /stats <from%> <to%> to list terms in that "
            "share of messages (document frequency, same as STOPWORD_DF_RATIO)."
        ),
        "stats_df": "terms in {lo}–{hi}% of {messages} messages ({count}):",
        "stats_df_shown": "{shown} of {total}",
        "stats_df_empty": "no terms in {lo}–{hi}% of {messages} messages",
        "stats_df_more": "…and {n} more",
        "bot_starting": "Bot is starting",
        "bot_up": (
            "Bot started, stats:\n{db}: {messages} messages, {windows} windows{span}"
            "{latency}\n"
            "chat: {title} (`{chat_id}`)"
        ),
        "bot_up_more": "\nalso indexing: {chats}",
        "bot_down": "Bot is down",
        "settings_title": "⚙️ <b>Settings</b>",
        "settings_lang_label": "Language:",
        "settings_lang_btn": "🌐 {next_lang_label}",
        "lang_set": "🇬🇧 Language set to English.",
        "bot_name": "Chat History Bot",
        "info_msg": (
            "🤖 <b>{bot_name}</b>\n\n"
            "📅 <b>Last update:</b> {last_commit}\n"
            "🧠 <b>Model:</b> {model} ({provider}){retention}\n"
            "🔗 <b>Source code:</b> {github_repo}\n"
            "{faq}"
            "\n❓ <b>How to ask</b>\n"
            "<b>In the group</b>\n"
            "• @mention me with a question\n"
            "• reply to someone with a bare @mention (their text is the question)\n"
            "• reply with @mention plus extra words\n"
            "• reply to my answers (no mention needed)\n"
            "• /ask with a question, or /ask then the next message\n"
            "• /similar_people @username, or /similar_people then forward a message — "
            "people with a similar #ichbin intro\n\n"
            "<b>In a DM</b> (group members only)\n"
            "• just type a question\n"
            "• /ask works the same way\n"
            "• follow-ups like “how much was it?” continue the last question\n\n"
            "💬 Feel free to contact @antmaxi for suggestions on what to improve "
            "or if you run into issues with the bot."
        ),
        "info_faq": (
            "📚 <b>FAQ:</b> answers also use <a href=\"{faq_site}\">{faq_site}</a>\n"
        ),
        "info_retention_cursor": (
            "\n🔒 The model provider has a zero-retention policy: your question "
            "and the chat excerpts used to answer it are not stored after the "
            "request and are not used to train models."
        ),
        "similar_prompt": "Send an @username, or forward a message from that person.",
        "similar_usage": (
            "Usage: /similar_people @username — or /similar_people, then an @username "
            "or a forwarded message."
        ),
        "similar_unknown": "I don't know @{username} yet.",
        "similar_no_intro": "No #ichbin intro for {name}, so there is nothing to compare.",
        "similar_hidden": "That forward hides the account. Send their @username instead.",
        "similar_not_person": "That forward is not from a person.",
        "similar_heading": "Similar",
        "similar_none": "No one else is close enough.",
        "similar_failed": "Could not look up similar people.",
        "unknown": "unknown",
    },
    "ru": {
        "not_member": "Вы не состоите в группе, которую обслуживает этот бот.",
        "help": (
            "Я отвечаю на вопросы по проиндексированной истории чатов и по FAQ сообщества.\n"
            "В основной группе упомяните меня (или ответьте на вопрос с упоминанием), "
            "ответьте на моё сообщение или /ask. В личке просто спросите.\n"
            "Команды: /ask, /ask <вопрос>, /cancel, /similar_people, /settings, /info"
        ),
        "help_admin": (
            "\nАдминам: /stats, /stats <a> <b> (слова в a–b% сообщений), "
            "/reviews, /reviews <n>, "
            "/reindex (недавнее), /reindex full, "
            "/resolve (имена; retry/stop), /who <id>"
        ),
        "ask_empty": "Задайте вопрос об истории этого чата или по FAQ.",
        "ask_prompt": "Какой у вас вопрос по чату {name}?",
        "ask_prompt_all": "Какой у вас вопрос по чату {name} и другим проиндексированным чатам?",
        "search_cancelled": "Поиск отменён.",
        "nothing_to_cancel": "Сейчас нечего отменять.",
        "cooldown": "Подождите {wait}, прежде чем спросить снова.",
        "quota_user": "Часовой лимит исчерпан. Попробуйте снова через {wait}.",
        "quota_global": "Часовой лимит бота исчерпан. Попробуйте снова через {wait}.",
        "wait_seconds": "{n} с",
        "wait_minutes": "{n} мин",
        "answer_failed": "Не получилось ответить на этот вопрос.",
        "go_to_first": "К первому сообщению",
        "go_to_faq": "Открыть статью FAQ",
        "sources": "Источники",
        "wrong_source": "Неверный источник",
        "report_saved": "Отметка сохранена.",
        "report_unavailable": "Отметить сохранённый ответ может только автор вопроса.",
        "rate_answer": "Оценить ответ",
        "rate_prompt": "Насколько полезен ответ? (0–5)",
        "rate_comment_prompt": (
            "По желанию ответьте комментарием для админов. "
            "Комментарий им отправится. По умолчанию вместе с вопросом и ответом."
        ),
        "rate_comment_received": "Комментарий сохранён — нажмите «Отправить».",
        "rate_submit": "Отправить",
        "rate_submit_no_qa": "Без вопроса и ответа",
        "rate_skip_comment": "Без комментария",
        "rate_cancel": "Отмена",
        "rate_thanks": "Спасибо, оценка сохранена.",
        "rate_unavailable": "Оценить может только автор вопроса.",
        "review_admin_dm_header": "Оценка ответа #{query_id} · {rating}/5 · пользователь {user_id}",
        "review_admin_dm_comment": "Комментарий: {comment}",
        "review_admin_dm_qa": "В: {question}\n\nО: {answer}",
        "review_admin_dm_no_qa": "(Вопрос и ответ не включены в это уведомление — см. /reviews.)",
        "review_source_hidden": (
            "Вопрос и ответ скрыты: отзыв опирается на чат, в котором вас нет."
        ),
        "reviews_empty": "Оценок ответов пока нет.",
        "reviews_header": "Оценки (показано {shown}, всего {total})",
        "reviews_usage": "Использование: /reviews или /reviews <лимит>",
        "reviews_sent_private": "Список оценок отправлен вам в личку.",
        "reviews_dm_failed": (
            "Не удалось отправить список в личку. Откройте чат с ботом (/start) "
            "и снова выполните /reviews."
        ),
        "reviews_notify_full": "админам: с вопросом и ответом",
        "reviews_notify_rating_only": "админам: только оценка",
        "reviews_row_header": "#{review_id} · {ts} · user {user_id} · ★{rating} · {flag}",
        "reviews_row_question": "В: {question}",
        "reviews_row_answer": "О: {answer}",
        "reviews_row_comment": "Комментарий: {comment}",
        "extra_excerpts": "Ещё из поиска, в ответ не вошло ({n})",
        "admins_only": "Только для админов.",
        "reindex_full": "Полная переиндексация…",
        "reindex_recent": "Обновляю недавнюю историю…",
        "reindex_done": "Готово: {windows} окон в {chats} чат(ах) за {elapsed}.",
        "reindex_failed": "Не получилось обновить индекс.",
        "resolve_start": (
            "Уточняю <b>{n}</b> человек в фоне — Telegram ограничивает частоту запросов, "
            "это может занять время.\n"
            "/resolve — статус · /resolve stop — пауза · /resolve retry — повторить пропущенных"
        ),
        "resolve_running": (
            "Уже идёт: <b>{done}</b> имён, <b>{missed}</b> не в группе, "
            "осталось <b>{pending}</b>."
        ),
        "resolve_progress": (
            "Имена: <b>{done}</b> уточнено, <b>{missed}</b> не в группе, "
            "осталось <b>{pending}</b>…"
        ),
        "resolve_last": "Последнее: {last}",
        "resolve_done": (
            "Готово: <b>{done}</b> имён, <b>{missed}</b> не в группе, "
            "<b>{failed}</b> ошибок. Осталось: <b>{pending}</b>.\n"
            "Запустите /reindex, чтобы переписать историю. "
            "/resolve продолжит; /resolve retry — повторить пропущенных."
        ),
        "resolve_none": (
            "Некого уточнять. Имён: <b>{resolved}</b>. "
            "Пропущено (ушли / не найдены): <b>{missed}</b>. "
            "/resolve retry — повторить пропущенных."
        ),
        "resolve_stopped": (
            "Пауза. <b>{done}</b> имён, <b>{missed}</b> не в группе, "
            "осталось <b>{pending}</b>. /resolve чтобы продолжить."
        ),
        "resolve_paused": (
            "Telegram просит подождать {wait} с — ставлю на паузу, чтобы не сжечь лимит.\n"
            "Пока <b>{done}</b> имён, осталось <b>{pending}</b>. /resolve чтобы продолжить."
        ),
        "resolve_usage": "Использование: /resolve, /resolve retry, /resolve stop",
        "who_usage": "Использование: /who <id> — или ответьте /who на сообщение",
        "who_not_found": "Нет имени для id {id}.",
        "who_alias_not_found": "Нет человека User {n}.",
        "who_id": "id: <code>{id}</code>",
        "who_name": "имя: {name}",
        "who_username": "username: @{username}",
        "who_alias": "псевдоним: User {n}",
        "who_export": "метка экспорта: {name}",
        "who_source": "источник: {source}",
        "who_messages": "сообщений: {n}",
        "stats": (
            "сообщений: {messages}\nокон: {windows}\n"
            "с эмбеддингами: {embedded}\nчатов: {chats}"
        ),
        "stats_span": "\nпервое: {first}\nпоследнее: {last}",
        "stats_queries": (
            "\n\nвопросов:\n"
            "за сутки: {day} (админы: {day_admin}, остальные: {day_other})\n"
            "за неделю: {week} (админы: {week_admin}, остальные: {week_other})\n"
            "за месяц: {month} (админы: {month_admin}, остальные: {month_other})"
        ),
        "stats_latency": (
            "\n\nвремя запроса:\n"
            "за сутки: {day}\n"
            "за неделю: {week}\n"
            "за месяц: {month}"
        ),
        "stats_search_latency": (
            "\n\nпоиск в базе:\n"
            "за сутки: {day}\n"
            "за неделю: {week}\n"
            "за месяц: {month}"
        ),
        "stats_llm_latency": (
            "\n\nзапрос к LLM:\n"
            "за сутки: {day}\n"
            "за неделю: {week}\n"
            "за месяц: {month}"
        ),
        "stats_latency_range": "{median} ± {std} (мин {min} / макс {max})",
        "stats_latency_mean": "{mean} ± {std}",
        "stats_latency_none": "нет данных",
        "stats_last_user": "\nпоследний запрос остальных: {when}",
        "stats_last_user_now": "сейчас используется",
        "stats_last_user_never": "никогда",
        "stats_usage": (
            "Использование: /stats — или /stats <от%> <до%>, чтобы вывести "
            "слова в этой доле сообщений (частота документов, как STOPWORD_DF_RATIO)."
        ),
        "stats_df": "слова в {lo}–{hi}% из {messages} сообщений ({count}):",
        "stats_df_shown": "{shown} из {total}",
        "stats_df_empty": "нет слов в {lo}–{hi}% из {messages} сообщений",
        "stats_df_more": "…и ещё {n}",
        "bot_starting": "Бот запускается",
        "bot_up": (
            "Бот запущен, статистика:\n{db}: {messages} сообщений, {windows} окон{span}"
            "{latency}\n"
            "чат: {title} (`{chat_id}`)"
        ),
        "bot_up_more": "\nтакже индексирую: {chats}",
        "bot_down": "Бот остановлен",
        "settings_title": "⚙️ <b>Настройки</b>",
        "settings_lang_label": "Язык:",
        "settings_lang_btn": "🌐 {next_lang_label}",
        "lang_set": "🇷🇺 Язык установлен: Русский.",
        "bot_name": "Бот истории чата",
        "info_msg": (
            "🤖 <b>{bot_name}</b>\n\n"
            "📅 <b>Последнее обновление:</b> {last_commit}\n"
            "🧠 <b>Модель:</b> {model} ({provider}){retention}\n"
            "🔗 <b>Исходный код:</b> {github_repo}\n"
            "{faq}"
            "\n❓ <b>Как спросить</b>\n"
            "<b>В группе</b>\n"
            "• упомяните меня с вопросом\n"
            "• ответьте на чужое сообщение голым упоминанием (этот текст станет вопросом)\n"
            "• ответьте упоминанием и своими словами\n"
            "• ответьте на мой ответ (упоминание не нужно)\n"
            "• /ask с вопросом или /ask, а вопрос — следующим сообщением\n"
            "• /similar_people @username или /similar_people и пересланное сообщение — "
            "люди с похожим #ichbin\n\n"
            "<b>В личке</b> (только участникам группы)\n"
            "• просто напишите вопрос\n"
            "• /ask работает так же\n"
            "• уточнения вроде «а сколько это стоило?» продолжают предыдущий вопрос\n\n"
            "💬 Пишите @antmaxi с предложениями по улучшению бота или если что-то "
            "не работает."
        ),
        "info_faq": (
            "📚 <b>FAQ:</b> ответы также используют <a href=\"{faq_site}\">{faq_site}</a>\n"
        ),
        "info_retention_cursor": (
            "\n🔒 Провайдер модели соблюдает политику нулевого хранения данных: "
            "ваш вопрос и фрагменты чата, по которым строится ответ, не "
            "сохраняются после запроса и не используются для обучения моделей."
        ),
        "similar_prompt": "Пришлите @username или перешлите сообщение этого человека.",
        "similar_usage": (
            "Использование: /similar_people @username — или /similar_people, затем @username "
            "или пересланное сообщение."
        ),
        "similar_unknown": "Я пока не знаю @{username}.",
        "similar_no_intro": "У {name} нет сообщения с #ichbin, сравнивать не с чем.",
        "similar_hidden": "В этой пересылке аккаунт скрыт. Пришлите @username.",
        "similar_not_person": "Эта пересылка не от человека.",
        "similar_heading": "Похожие",
        "similar_none": "Больше никого достаточно похожего нет.",
        "similar_failed": "Не получилось найти похожих людей.",
        "unknown": "неизвестно",
    },
}

# Overwritten in place on the placeholder reply while retrieve+LLM run.
THINKING: dict[str, tuple[str, ...]] = {
    "en": (
        "Thinking…",
        "Searching…",
        "Looking…",
        "Digging…",
        "Scanning…",
        "Reading…",
        "Checking…",
        "Hunting…",
        "Sifting…",
        "Browsing…",
    ),
    "ru": (
        "Думаю…",
        "Ищу…",
        "Смотрю…",
        "Копаюсь…",
        "Просматриваю…",
        "Читаю…",
        "Проверяю…",
        "Рыщу…",
        "Перебираю…",
        "Листаю…",
    ),
}


def normalize_lang(lang: str | None) -> str:
    if lang in T:
        return lang
    return DEFAULT_LANG


def next_ui_lang(current: str) -> str:
    current = normalize_lang(current)
    idx = SUPPORTED_LANGS.index(current)
    return SUPPORTED_LANGS[(idx + 1) % len(SUPPORTED_LANGS)]


def t(lang: str | None, key: str, **kwargs: object) -> str:
    lang = normalize_lang(lang)
    text = T[lang][key]
    if kwargs:
        return text.format(**kwargs)
    return text


def thinking_phrase(lang: str | None, previous: str = "") -> str:
    """Random waiting synonym in `lang`, different from `previous` when possible."""
    lang = normalize_lang(lang)
    choices = THINKING[lang]
    others = tuple(p for p in choices if p != previous)
    return random.choice(others or choices)


_BAR_WIDTH = 10
_BAR_FILL = "█"
_BAR_EMPTY = "░"
# Shorter than this, an elapsed/typical ratio is too noisy to show as %.
_ESTIMATE_MIN_TYPICAL_S = 3.0


def fmt_elapsed(seconds: float) -> str:
    """Compact running time: `0:12`, `3:05`, `1:02:33`."""
    s = max(0, int(seconds))
    hours, rem = divmod(s, 3600)
    minutes, sec = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{sec:02d}"
    return f"{minutes}:{sec:02d}"


def progress_bar(pct: int, width: int = _BAR_WIDTH) -> str:
    pct = max(0, min(100, int(pct)))
    filled = min(width, round(width * pct / 100))
    return _BAR_FILL * filled + _BAR_EMPTY * (width - filled)


def progress_status(head: str, pct: int | None, elapsed: str) -> str:
    """Status line with optional bar+% and always-on elapsed time."""
    if pct is None:
        return f"{head}\n{elapsed}"
    return f"{head}\n{progress_bar(pct)} {pct}% · {elapsed}"


def reindex_pct(done: int, total: int | None) -> int:
    """Embedding completion. Unknown total (still planning) is 0%; no work is 100%."""
    if total is None:
        return 0
    if total <= 0:
        return 100
    return min(100, max(0, int(100 * done / total)))


def estimated_pct(elapsed_s: float, typical_s: float | None) -> int | None:
    """Percent of a typical duration, or None when we cannot estimate.

    Caps at 95% so a slow request does not sit on a finished-looking bar.
    """
    if typical_s is None or typical_s < _ESTIMATE_MIN_TYPICAL_S:
        return None
    return min(95, max(0, int(100 * max(0.0, elapsed_s) / typical_s)))


def settings_text(lang: str) -> str:
    lang = normalize_lang(lang)
    return (
        f"{t(lang, 'settings_title')}\n\n"
        f"{t(lang, 'settings_lang_label')} {LANG_NATIVE_NAME[lang]}"
    )
