"""Streamlit UI for the Library Assistant Bot (PS15). Run: streamlit run app.py"""
import streamlit as st

from library_bot import load_catalogue, recommend

st.set_page_config(page_title="Library Assistant Bot", page_icon="📚")
st.title("📚 Library Assistant Bot")
st.caption("Ask for books by topic or author, e.g. 'machine learning', 'books by Silberschatz', 'Java for beginners'.")

df = load_catalogue()

with st.sidebar:
    st.header("About")
    st.write(f"Catalogue size: **{len(df)}** books")
    st.write("Flow: CSV → keyword filter → LLM picks & explains top 3.")
    show_matches = st.checkbox("Show matched catalogue rows", value=False)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "Hi! Tell me a topic or an author and I'll recommend books from our library."}
    ]

for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if query := st.chat_input("What would you like to read?"):
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    with st.chat_message("assistant"):
        with st.spinner("Searching the catalogue..."):
            try:
                answer, matched = recommend(df, query)
            except Exception as e:  # API key missing, rate limit, network, etc.
                answer, matched = f"⚠️ Something went wrong: {type(e).__name__}: {e}", None
        st.markdown(answer)
        if show_matches and matched is not None and not matched.empty:
            st.dataframe(matched.drop(columns=["_search"]), hide_index=True)
    st.session_state.messages.append({"role": "assistant", "content": answer})
