import ebooklib
from ebooklib import epub
from bs4 import BeautifulSoup
from pathlib import Path

# Open the downloaded book
book = epub.read_epub("alice.epub")

all_text = []

# Extract text from each chapter
for item in book.get_items():

    if item.get_type() == ebooklib.ITEM_DOCUMENT:

        soup = BeautifulSoup(
            item.get_content(),
            "html.parser"
        )

        chapter_text = soup.get_text(separator=" ", strip=True)

        all_text.append(chapter_text)

# Combine all chapters
text = "\n".join(all_text)

# Save as training data
Path("data/input.txt").write_text(
    text,
    encoding="utf-8"
)

print("Dataset prepared successfully!")
print("Total characters:", len(text))