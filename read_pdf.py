
import fitz
import os

# Location of the curriculum PDF
PDF_PATH = "data/curriculum.pdf"

# Check if PDF exists
if not os.path.exists(PDF_PATH):
    print("Error: Curriculum PDF not found!")
    exit()

# Open the PDF
document = fitz.open(PDF_PATH)

print("================================")
print("       CAMPUSMIND AI")
print("================================")

# Display total pages
print("Total PDF pages:", len(document))

# Extract text from every page
for page_number, page in enumerate(document):

    text = page.get_text()

    if text.strip():
        print(f"\n--- Page {page_number + 1} ---")
        print(text[:500])

print("\nPDF reading completed successfully!")
