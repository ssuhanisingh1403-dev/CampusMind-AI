
from transformers import pipeline

print("Loading CampusMind AI...")

chatbot = pipeline(
    "text-generation",
    model="Qwen/Qwen2.5-0.5B-Instruct",
    device=-1
)

messages = [
    {
        "role": "user",
        "content": "Explain artificial intelligence in simple words."
    }
]

response = chatbot(
    messages,
    max_new_tokens=100,
    do_sample=False
)

print("\nAI Response:")
print(response[0]["generated_text"][-1]["content"])
