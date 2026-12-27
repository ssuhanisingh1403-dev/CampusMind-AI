
import fitz
import torch
import time
import psutil
import os
import csv

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# 1. PROJECT SETTINGS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

PDF_PATH = BASE_DIR / "curriculum.pdf"
LOG_PATH = BASE_DIR / "evaluation_log.csv"

MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"

process = psutil.Process(os.getpid())

# ==========================================
# 2. READ THE PDF
# ==========================================

print("\nLoading university curriculum...")

document = fitz.open(PDF_PATH)

chunks = []
pages = []

for page_number, page in enumerate(document):

    text = page.get_text()
    words = text.split()

    for start in range(0, len(words), 120):

        chunk = " ".join(words[start:start + 120])

        if chunk.strip():
            chunks.append(chunk)
            pages.append(page_number + 1)

print("Total PDF pages:", len(document))
print("Total text chunks:", len(chunks))

if len(document) < 40:
    print("WARNING: Assignment requires at least 40 pages.")

if not chunks:
    raise ValueError("No readable text found in PDF.")

# ==========================================
# 3. CREATE SEARCH SYSTEM
# ==========================================

print("\nCreating document search index...")

vectorizer = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2)
)

document_vectors = vectorizer.fit_transform(chunks)

# ==========================================
# 4. LOAD LOCAL AI MODEL
# ==========================================

print("\nLoading Qwen AI model...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    local_files_only=True
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32,
    local_files_only=True
)

model.eval()

print("\nCampusMind AI is ready!")
print("Ask questions about your curriculum.")
print("Type 'exit' to close.")

# ==========================================
# 5. QUESTION ANSWERING
# ==========================================

while True:

    question = input("\nYou: ").strip()

    if question.lower() == "exit":
        print("Thank you for using CampusMind AI!")
        break

    if not question:
        continue

    # Find relevant passages

    question_vector = vectorizer.transform([question])

    scores = cosine_similarity(
        question_vector,
        document_vectors
    ).flatten()

    top_indices = scores.argsort()[-3:][::-1]

    context = ""
    source_pages = []

    for index in top_indices:

        if scores[index] <= 0:
            continue

        context += chunks[index] + "\n\n"
        source_pages.append(pages[index])

    if not context:

        print("\nCampusMind AI: No relevant information found.")
        print("Source pages: None")
        continue

    # ======================================
    # 6. PREPARE AI PROMPT
    # ======================================

    messages = [
        {
            "role": "system",
            "content": (
                "You are CampusMind AI, a university curriculum assistant. "
                "Answer only using the supplied document context. "
                "If the answer is unavailable, clearly say so. "
                "Never invent information."
            )
        },
        {
            "role": "user",
            "content": (
                f"Document context:\n{context}\n"
                f"Question: {question}\n"
                "Give a clear and concise answer."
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

    # ======================================
    # 7. GENERATE ANSWER AND MEASURE
    # ======================================

    start_time = time.perf_counter()

    with torch.inference_mode():

        output = model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False
        )

    response_time = time.perf_counter() - start_time

    memory_used = (
        process.memory_info().rss / (1024 ** 2)
    )

    answer_tokens = output[0][
        inputs["input_ids"].shape[1]:
    ]

    answer = tokenizer.decode(
        answer_tokens,
        skip_special_tokens=True
    )

    # ======================================
    # 8. DISPLAY RESULTS
    # ======================================

    source_pages = sorted(set(source_pages))

    print("\nCampusMind AI:", answer)

    print("Source pages:", source_pages)

    print(f"Response time: {response_time:.2f} seconds")

    print(f"Memory usage: {memory_used:.2f} MB")

    print("-" * 55)

    # ======================================
    # 9. SAVE PERFORMANCE LOG
    # ======================================

    file_exists = LOG_PATH.exists()

    with open(LOG_PATH, "a", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        if not file_exists:
            writer.writerow([
                "Question",
                "AI Answer",
                "Source Pages",
                "Response Time (seconds)",
                "Memory Usage (MB)",
                "Correctness",
                "Hallucination"
            ])

        writer.writerow([
            question,
            answer,
            source_pages,
            round(response_time, 2),
            round(memory_used, 2),
            "To evaluate",
            "To evaluate"
        ])

print("\nEvaluation log saved at:", LOG_PATH)

