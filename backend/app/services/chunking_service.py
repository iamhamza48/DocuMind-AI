def create_chunks(pages, chunk_size=700, overlap=100):
    chunks = []

    for page in pages:
        page_number = page["page_number"]
        text = page["text"]

        start = 0

        while start < len(text):
            end = start + chunk_size
            chunk_text = text[start:end]

            if chunk_text.strip():
                chunks.append({
                    "page_number": page_number,
                    "chunk_text": chunk_text.strip()
                })

            start = end - overlap

    return chunks