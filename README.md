
# CampusMind AI
### Offline University Curriculum Assistant

**Developer:** Suhani Singh

**Role:** AI and Data Science Intern Assignment

## Project Overview

CampusMind AI is an offline AI assistant that answers questions using university curriculum documents and provides source page references.

## Features

- Local AI model inference
- PDF text extraction
- TF-IDF document retrieval
- Question answering
- Source page references
- Response time measurement
- Memory usage measurement
- Evaluation logging

## Technology Stack

- Python
- Qwen2.5-0.5B-Instruct
- Hugging Face Transformers
- PyTorch
- PyMuPDF
- Scikit-learn
- Psutil

## Project Architecture

PDF Document → Text Extraction → Text Chunking → TF-IDF Retrieval → Qwen Model → Answer with Page References

## How to Run

Install dependencies:

pip install torch transformers accelerate pymupdf scikit-learn psutil

Run the assistant:

python data/ask_pdf.py

Run the evaluation:

python data/evaluate.py

## Evaluation

The project uses 25 test questions:
- 10 Easy
- 10 Hard
- 5 Out-of-document questions

Performance metrics include:
- Accuracy
- Response time
- Memory usage
- Hallucination rate

Final scores must be calculated from actual testing.

## Preliminary Performance Observation

One observed response:
- Response time: 45.37 seconds
- Memory usage: 2432.17 MB

These are preliminary individual measurements, not final averages.

## Limitations

- CPU inference can be slow.
- Retrieval may return irrelevant passages.
- Small language models can hallucinate.
- Answers require verification against source documents.

## AI Tools Disclosure

ChatGPT was used for coding assistance, debugging and documentation. Qwen2.5-0.5B-Instruct was used as the locally running AI model.

## Future Improvements

- Better document retrieval
- Improved response speed
- Stronger hallucination detection
- Streamlit user interface
