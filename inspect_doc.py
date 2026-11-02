with open("docs/earnings.txt", encoding="utf-8") as f:
    text = f.read()

paragraphs = [p for p in text.split("\n\n") if p.strip()]

print(f"Characters: {len(text):,}")
print(f"Words: {len(text.split()):,}")
print(f"Paragraphs (split on blank lines): {len(paragraphs)}")
print("\n--- First 500 characters ---")
print(text[:500])