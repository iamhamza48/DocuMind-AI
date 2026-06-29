import fitz


def extract_text_from_pdf(file_path: str):
    document = fitz.open(file_path)

    pages = []

    for page_number, page in enumerate(document, start=1):
        page_text = page.get_text()

        pages.append({
            "page_number": page_number,
            "text": page_text
        })

    page_count = document.page_count
    document.close()

    full_text = ""

    for page in pages:
        full_text += f"\n--- Page {page['page_number']} ---\n"
        full_text += page["text"]

    return {
        "text": full_text.strip(),
        "pages": pages,
        "page_count": page_count
    }