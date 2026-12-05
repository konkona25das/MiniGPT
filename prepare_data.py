
from pathlib import Path
from ebooklib import epub, ITEM_DOCUMENT
from bs4 import BeautifulSoup
import re
import shutil

books = [
    Path("data/books/alice.epub"),
    Path("data/books/looking_through_the_glass.epub")
]

all_chapters = []

for book_path in books:
    print(f"\nReading: {book_path.name}")

    book = epub.read_epub(str(book_path))
    book_chapters = []

    # Follow the EPUB's reading order
    for item_id, _ in book.spine:
        item = book.get_item_with_id(item_id)

        if item is None or item.get_type() != ITEM_DOCUMENT:
            continue

        soup = BeautifulSoup(item.get_content(), "html.parser")

        # Find the chapter heading
        heading = soup.find(["h1", "h2", "h3"])

        if heading is None:
            continue

        title = heading.get_text(" ", strip=True)

        # Keep only chapters beginning with Roman numerals I-XII
        if not re.match(
            r"^(XII|XI|X|IX|VIII|VII|VI|V|IV|III|II|I)\b",
            title
        ):
            continue

        # Extract paragraphs, preserving paragraph breaks
        paragraphs = []

        for paragraph in soup.find_all("p"):
            text = paragraph.get_text(" ", strip=True)
            if text:
                paragraphs.append(text)

        if paragraphs:
            chapter_text = title + "\n\n" + "\n\n".join(paragraphs)
            book_chapters.append(chapter_text)

    print("Chapters found:", len(book_chapters))

    if len(book_chapters) != 12:
        print("WARNING: Expected 12 chapters. Please check this EPUB.")
    
    all_chapters.extend(book_chapters)

# Clean invisible characters and spacing
text = "\n\n".join(all_chapters)
text = text.replace("\ufeff", "")
text = text.replace("\u200b", "")
text = text.replace("\u2060", "")
text = text.replace("\xa0", " ")
text = re.sub(r"[ \t]+", " ", text)
text = re.sub(r" +([,.;:!?])", r"\1", text)

# Save the cleaned dataset
output_path = Path("data/input.txt")
output_path.parent.mkdir(parents=True, exist_ok=True)

if output_path.exists():
    shutil.copy2(output_path, "data/input_backup.txt")
    print("\nOld dataset backed up.")

output_path.write_text(text, encoding="utf-8")

print("\nDATASET PREPARATION COMPLETED")
print("Total chapters:", len(all_chapters))
print("Total characters:", len(text))
print("Saved to:", output_path)
