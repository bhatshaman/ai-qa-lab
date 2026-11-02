def chunk_text(text, size=150, overlap=30):
    """Split text into chunks of `size` words; each repeats the last `overlap` words of the previous one."""
    words = text.split()
    step = size - overlap
    chunks = {}
    for i, start in enumerate(range(0, len(words), step)):
        chunks[f"c{i + 1}"] = " ".join(words[start:start + size])
        if start + size >= len(words):
            break
    return chunks

if __name__ == "__main__":
    with open("docs/earnings.txt", encoding="utf-8") as f:
        text = f.read()

    chunks = chunk_text(text)
    sizes = [len(c.split()) for c in chunks.values()]
    print(f"Chunks: {len(chunks)} | words per chunk: min {min(sizes)}, max {max(sizes)}")

    print("\n--- c1 ---\n" + chunks["c1"])
    print("\n--- c2 ---\n" + chunks["c2"])

    print("\n--- All chunks (first 80 characters) ---")
    for cid, c in chunks.items():
        print(f"{cid}: {c[:80]}")