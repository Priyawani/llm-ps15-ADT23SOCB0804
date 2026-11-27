# Library Assistant Bot (PS15)

**Problem statement:** Students can't easily find books. This chatbot recommends books from a library
catalogue CSV by topic or author. It filters the catalogue by keyword with pandas, then sends only the
matching rows to an LLM, which picks and explains the top 3 books.

## How it works
1. Load `catalogue.csv` with pandas
2. Extract keywords from the student's request and filter matching rows
3. Send the matching rows + request to the LLM (prompt forbids inventing books)
4. Show the top-3 recommendations in a Streamlit chat UI

## Run it
```bash
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env  -> then add your API key
streamlit run app.py
```

Supports Gemini, Groq, OpenAI or local Ollama via `LLM_PROVIDER` in `.env`.

## Files
- `app.py` – Streamlit chat UI
- `library_bot.py` – CSV loading, keyword filter, prompt, LLM call
- `catalogue.csv` – 40-book sample catalogue

## Screenshots
_Add 1–2 screenshots here._
![Query 1](screenshots/1.png)

![Query 2](screenshots/2.png)

![Query 3](screenshots/3.png)
