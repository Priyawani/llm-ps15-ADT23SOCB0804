from library_bot import load_catalogue, filter_catalogue, rows_to_text
df = load_catalogue()
for q in ["recommend me books on machine learning", "books by Silberschatz",
          "Java for beginners", "cryptography", "xyzzy nonsense", "please suggest a good book"]:
    r = filter_catalogue(df, q)
    print(f"\nQ: {q}  -> {len(r)} rows")
    print(r[["book_id", "title", "author", "score"]].head(4).to_string(index=False) if len(r) else "(none)")
