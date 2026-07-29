

import os
import sys
import requests
from pypdf import PdfReader

GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
MODEL = "llama-3.3-70b-versatile"


def extract_text(pdf_path):
    reader = PdfReader(pdf_path)
    text = ""
    for i, page in enumerate(reader.pages, start=1):
        text += page.extract_text() or ""
        text += "\n\n"
    return text.strip()


def ask_groq(question, document_text, history):
    system_prompt = (
        "You are a helpful assistant. Answer the user's question using ONLY "
        "the document text below. If the answer isn't in the document, say so "
        "clearly instead of guessing.\n\n"
        f"--- DOCUMENT ---\n{document_text[:60000]}\n--- END DOCUMENT ---"
    )

    messages = [{"role": "system", "content": system_prompt}] + history + [
        {"role": "user", "content": question}
    ]

    response = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={
            "Authorization": f"Bearer {GROQ_API_KEY}",
            "Content-Type": "application/json",
        },
        json={"model": MODEL, "messages": messages, "max_tokens": 800},
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def main():
    if not GROQ_API_KEY:
        print("Error: set the GROQ_API_KEY environment variable first.")
        sys.exit(1)

    if len(sys.argv) < 2:
        print("Usage: python marcos.py path/to/file.pdf")
        sys.exit(1)

    pdf_path = sys.argv[1]
    print(f"Reading {pdf_path} ...")
    document_text = extract_text(pdf_path)

    if len(document_text) < 20:
        print("Couldn't find readable text in this PDF (it may be a scanned image).")
        sys.exit(1)

    print(f"Loaded {len(document_text.split())} words. Ask questions below (type 'quit' to exit).\n")

    history = []
    while True:
        question = input("You: ").strip()
        if question.lower() in ("quit", "exit"):
            break
        if not question:
            continue

        answer = ask_groq(question, document_text, history)
        print(f"\nAI: {answer}\n")

        history.append({"role": "user", "content": question})
        history.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
