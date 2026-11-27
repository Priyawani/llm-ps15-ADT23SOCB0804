"""Core logic for the Library Assistant Bot (PS15).

Flow: load CSV -> keyword filter -> send matching rows to LLM -> top-3 answer.
"""
import os
import re

import pandas as pd
from dotenv import load_dotenv
from openai import OpenAI, NotFoundError

load_dotenv()

CATALOGUE_PATH = os.path.join(os.path.dirname(__file__), "catalogue.csv")
SEARCH_COLUMNS = ["title", "author", "subject", "description"]
MAX_ROWS_TO_LLM = 12
_RESOLVED_MODEL = None
_SKIP_MODEL_PARTS = ("image", "tts", "audio", "live", "embedding", "guard", "whisper")

STOPWORDS = {
    "i", "me", "my", "we", "a", "an", "the", "and", "or", "of", "to", "in", "on",
    "for", "by", "with", "about", "any", "some", "is", "are", "can", "you", "please",
    "want", "need", "looking", "find", "show", "give", "suggest", "recommend",
    "good", "best", "book", "books", "author", "authors", "topic", "topics",
    "related", "something", "read", "study", "from", "that",
}

# Provider settings come from .env, so the same code works with
# Gemini, Groq, OpenAI or a local Ollama model (all OpenAI-compatible).
PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai/", "gemini-2.5-flash"),
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "openai": (None, "gpt-4o-mini"),
    "ollama": ("http://localhost:11434/v1", "llama3.2"),
}

SYSTEM_PROMPT = """You are a friendly university library assistant.
You will receive a student's request and a list of catalogue rows that matched it.

Rules:
1. Recommend ONLY books that appear in the provided rows. Never invent books or authors.
2. Pick the top 3 most relevant books (fewer if fewer are relevant).
3. For each book give: title, author, book_id, availability (copies available), and
   1-2 sentences explaining why it fits the student's request.
4. Use a numbered list, then end with one short follow-up question.
5. Be concise and encouraging."""


def load_catalogue(path: str = CATALOGUE_PATH) -> pd.DataFrame:
    df = pd.read_csv(path).fillna("")
    df["_search"] = df[SEARCH_COLUMNS].agg(" ".join, axis=1).str.lower()
    return df


def extract_keywords(query: str) -> list[str]:
    words = re.findall(r"[a-zA-Z0-9\+\#]+", query.lower())
    keywords = []
    for w in words:
        if w in STOPWORDS or len(w) < 2:
            continue
        keywords.append(w[:-1] if w.endswith("s") and len(w) > 3 else w)  # crude plural strip
    return keywords


def filter_catalogue(df: pd.DataFrame, query: str, limit: int = MAX_ROWS_TO_LLM) -> pd.DataFrame:
    """Keyword filter: score each row by how many keywords it contains."""
    keywords = extract_keywords(query)
    if not keywords:
        return df.iloc[0:0]
    scores = df["_search"].apply(lambda text: sum(k in text for k in keywords))
    matched = df[scores > 0].assign(score=scores[scores > 0])
    return matched.sort_values("score", ascending=False).head(limit)


def rows_to_text(rows: pd.DataFrame) -> str:
    lines = []
    for _, r in rows.iterrows():
        lines.append(
            f"- ID: {r.book_id} | Title: {r.title} | Author: {r.author} | Subject: {r.subject} "
            f"| Year: {r.year} | Copies available: {r.copies_available} | About: {r.description}"
        )
    return "\n".join(lines)


def get_client() -> tuple[OpenAI, str]:
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()
    if provider not in PROVIDERS:
        raise ValueError(f"LLM_PROVIDER must be one of {list(PROVIDERS)}")
    base_url, default_model = PROVIDERS[provider]
    api_key = os.getenv("LLM_API_KEY", "ollama" if provider == "ollama" else "")
    if not api_key:
        raise ValueError("LLM_API_KEY is missing. Copy .env.example to .env and add your key.")
    model = os.getenv("LLM_MODEL", default_model)
    return OpenAI(api_key=api_key, base_url=base_url), model


def _list_model_ids(client: OpenAI) -> list[str]:
    return [m.id for m in client.models.list()]


def _pick_chat_model(provider: str, model_ids: list[str]) -> str | None:
    wanted = {"gemini": "flash", "groq": "llama"}.get(provider)
    candidates = [
        mid for mid in model_ids
        if not any(part in mid.lower() for part in _SKIP_MODEL_PARTS)
        and (not wanted or wanted in mid.lower())
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda mid: tuple(int(n) for n in re.findall(r"\d+", mid)[:3]), reverse=True)
    candidates.sort(key=lambda mid: ("lite" in mid.lower(), "preview" in mid.lower()))
    return candidates[0]


def recommend(df: pd.DataFrame, query: str) -> tuple[str, pd.DataFrame]:
    """Return (answer_text, matched_rows)."""
    matched = filter_catalogue(df, query)
    if matched.empty:
        return (
            "Sorry, I couldn't find any books in the catalogue matching that. "
            "Try a different topic, subject or author name (e.g. 'machine learning', 'Java', 'Silberschatz').",
            matched,
        )
    client, model = get_client()
    if _RESOLVED_MODEL:
        model = _RESOLVED_MODEL
    user_msg = f"Student request: {query}\n\nMatching catalogue rows:\n{rows_to_text(matched)}"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]

    def chat(model_name: str):
        return client.chat.completions.create(
            model=model_name,
            temperature=0.3,
            messages=messages,
        )

    try:
        resp = chat(model)
    except NotFoundError:
        provider = os.getenv("LLM_PROVIDER", "gemini").lower()
        try:
            ids = _list_model_ids(client)
        except Exception as exc:
            raise RuntimeError(
                f"Could not list models for provider '{provider}' after a 404: {type(exc).__name__}: {exc}"
            ) from exc
        chosen = _pick_chat_model(provider, ids)
        if not chosen:
            raise RuntimeError(
                f"No usable chat model for provider '{provider}'. "
                f"Models visible to this key: {', '.join(ids) or '(none)'}"
            ) from None
        print(f"[library_bot] Chosen model: {chosen} | add to .env: LLM_MODEL={chosen}")
        _RESOLVED_MODEL = chosen
        resp = chat(chosen)
    return resp.choices[0].message.content, matched
