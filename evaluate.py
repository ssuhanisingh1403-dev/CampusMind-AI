
import csv
import time
import psutil
import fitz
import torch

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. FILE PATHS
# ==========================================

BASE = Path(__file__).resolve().parent

PDF = BASE / "curriculum.pdf"
QUESTIONS = BASE / "evaluation_questions.csv"
RESULTS = BASE / "evaluation_results.csv"

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

process = psutil.Process()

# ==========================================
# 2. CHECK FILES
# ==========================================

print("\nCampusMind AI Evaluation")
print("-" * 50)

if not PDF.exists():
    raise FileNotFoundError(f"PDF not found: {PDF}")

if not QUESTIONS.exists():
    raise FileNotFoundError(
        f"Questions CSV not found: {QUESTIONS}"
    )

# ==========================================
# 3. READ PDF
# ==========================================

print("\nLoading curriculum PDF...")

doc = fitz.open(PDF)

chunks = []
pages = []

for page_number, page in enumerate(doc):

    text = page.get_text()
    words = text.split()

    for start in range(0, len(words), 120):

        chunk = " ".join(words[start:start + 120])

        if chunk.strip():
            chunks.append(chunk)
            pages.append(page_number + 1)

print("Total PDF pages:", len(doc))
print("Total text chunks:", len(chunks))

if len(doc) < 40:
    print("WARNING: PDF contains fewer than 40 pages.")

if not chunks:
    raise ValueError("No readable text found in PDF.")

# ==========================================
# 4. CREATE RETRIEVAL INDEX
# ==========================================

print("\nCreating search index...")

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

vectors = vectorizer.fit_transform(chunks)

# ==========================================
# 5. LOAD LOCAL AI MODEL
# ==========================================

print("\nLoading Qwen model...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL,
    local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    torch_dtype=torch.float32,
    local_files_only=True
)

model.eval()

print("Model loaded successfully!")

# ==========================================
# 6. READ QUESTIONS CSV
# ==========================================

print("\nReading evaluation questions...")

with open(
    QUESTIONS,
    "r",
    encoding="utf-8-sig",
    newline=""
) as file:

    reader = csv.DictReader(file)

    if not reader.fieldnames:
        raise ValueError("CSV file has no header row.")

    print("CSV columns found:", reader.fieldnames)

    questions = []

    for row in reader:

        cleaned_row = {
            key.strip().lstrip("\ufeff").lower(): (
                value.strip() if value else ""
            )
            for key, value in row.items()
            if key is not None
        }

        questions.append(cleaned_row)

if not questions:
    raise ValueError("No questions found in CSV.")

print("Total questions:", len(questions))

if len(questions) != 25:
    print("WARNING: Expected exactly 25 questions.")

# ==========================================
# 7. EVALUATE QUESTIONS
# ==========================================

results = []

for i, row in enumerate(questions, 1):

    question = row.get("question", "")
    category = row.get("category", "")

    if not question:
        print("Skipping empty question:", i)
        continue

    print("\n" + "=" * 55)
    print(f"TEST {i}/{len(questions)}")
    print("Category:", category)
    print("Question:", question)

    start_time = time.perf_counter()

    # Retrieve relevant passages

    q_vector = vectorizer.transform([question])

    scores = cosine_similarity(
        q_vector,
        vectors
    ).flatten()
    indices = scores.argsort()[-5:][::-1]



    context = ""
    source_pages = []

    for index in indices:

        if scores[index] > 0:

            context += chunks[index] + "\n\n"
            source_pages.append(pages[index])

    # Handle questions absent from the document

    if category.lower() == "not in document":

        instruction = (
            "This is an out-of-document test. "
            "Use only the supplied context. "
            "If the context does not contain the answer, "
            "say that the information is not available "
            "in the document. Never use outside knowledge."
        )

    else:

        instruction = (
            "You are a university curriculum assistant. "
            "Answer only using the supplied document context. "
            "If information is missing, clearly say so. "
            "Never invent facts."
        )

    # Prepare prompt

    messages = [
        {
            "role": "system",
            "content": instruction
        },
        {
            "role": "user",
            "content": (
                f"Document context:\n{context}\n"
                f"Question: {question}\n"
                "Give a concise answer."
            )
        }
    ]

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt"
    )

    # Generate answer

    with torch.inference_mode():

        output = model.generate(
            **inputs,
            max_new_tokens=100,
            do_sample=False
        )

    answer = tokenizer.decode(
        output[0][inputs["input_ids"].shape[1]:],
        skip_special_tokens=True
    )

    # Performance measurements

    elapsed = time.perf_counter() - start_time

    memory = (
        process.memory_info().rss / (1024 ** 2)
    )

    source_pages = sorted(set(source_pages))

    print("\nAI Answer:", answer)
    print("Source pages:", source_pages)
    print(f"Response time: {elapsed:.2f} seconds")
    print(f"Memory usage: {memory:.2f} MB")

    # Save result

    results.append({

        "ID": row.get("id", ""),
        "Category": category,
        "Question": question,
        "Expected Answer": row.get(
            "expected answer", ""
        ),
        "Actual Answer": answer,
        "Source Pages": source_pages,
        "Response Time": round(elapsed, 2),
        "Memory MB": round(memory, 2),
        "Correct": "To evaluate",
        "Hallucination": "To evaluate"

    })

# ==========================================
# 8. SAVE RESULTS CSV
# ==========================================

if results:

    with open(
        RESULTS,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )

        writer.writeheader()
        writer.writerows(results)

# ==========================================
# 9. PERFORMANCE SUMMARY
# ==========================================

if results:

    average_time = sum(
        r["Response Time"] for r in results
    ) / len(results)

    average_memory = sum(
        r["Memory MB"] for r in results
    ) / len(results)

    print("\n" + "=" * 55)
    print("CAMPUSMIND AI - EVALUATION SUMMARY")
    print("=" * 55)

    print("Questions evaluated:", len(results))

    print(
        f"Average response time: {average_time:.2f} seconds"
    )

    print(
        f"Average memory usage: {average_memory:.2f} MB"
    )

    print("\nResults saved successfully!")
    print("File location:", RESULTS)

print("\nManually verify correctness and hallucinations.")
