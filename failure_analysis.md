
# CampusMind AI – Failure Analysis

## Failure 1: Irrelevant Document Retrieval

Issue:
The TF-IDF retrieval system may select passages containing similar keywords but unrelated meaning.

Impact:
The AI may generate an inaccurate answer.

Proposed Fix:
Improve semantic search and experiment with different chunk sizes.

## Failure 2: Hallucinated Information

Issue:
The small language model may generate unsupported information.

Impact:
Students may receive incorrect academic information.

Proposed Fix:
Strengthen document-grounding instructions and validate answers against retrieved passages.

## Failure 3: Slow Response Time

Issue:
Local CPU-based model inference takes considerable time.

Impact:
Students may experience delays.

Proposed Fix:
Optimize inference and reduce unnecessary context.

