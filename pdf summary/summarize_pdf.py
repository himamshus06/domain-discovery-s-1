"""
PDF Summarizer using Groq (free open-source LLMs like LLaMA 3)
--------------------------------------------------------------
Setup:
  1. pip install pypdf groq
  2. Get a free API key at https://console.groq.com
  3. Set it: export GROQ_API_KEY="your_key_here"
     OR just paste it into the GROQ_API_KEY variable below.

Usage:
  python summarize_pdf.py path/to/your.pdf
"""

import sys
import os
from pypdf import PdfReader
from groq import Groq

# ── Config ────────────────────────────────────────────────────────────────────
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")   # or paste key here
MODEL = "llama-3.3-70b-versatile"                       # free, fast, open-source
MAX_CHARS    = 12_000                                 # ~3k tokens; raise if needed
# ─────────────────────────────────────────────────────────────────────────────


def extract_text(pdf_path: str) -> str:
    reader = PdfReader(pdf_path)
    pages  = [page.extract_text() or "" for page in reader.pages]
    text   = "\n\n".join(pages).strip()
    if not text:
        raise ValueError("No extractable text found. The PDF may be scanned/image-based.")
    return text


def summarize(text: str) -> str:
    if not GROQ_API_KEY:
        raise EnvironmentError(
            "No API key found. Set GROQ_API_KEY env var or paste it into the script.\n"
            "Get a free key at https://console.groq.com"
        )

    client = Groq(api_key=GROQ_API_KEY)

    # Truncate if the PDF is very long
    truncated = text[:MAX_CHARS]
    if len(text) > MAX_CHARS:
        print(f"⚠  PDF is large — summarising first {MAX_CHARS:,} characters.\n")

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant that summarises documents clearly and concisely. "
                    "Structure your summary with: a 2–3 sentence overview, then key points as bullet points."
                ),
            },
            {
                "role": "user",
                "content": f"Please summarise the following document:\n\n{truncated}",
            },
        ],
    )
    return response.choices[0].message.content


def main():
    if len(sys.argv) < 2:
        print("Usage: python summarize_pdf.py <path/to/file.pdf>")
        sys.exit(1)

    pdf_path = sys.argv[1]

    if not os.path.exists(pdf_path):
        print(f"Error: file not found — {pdf_path}")
        sys.exit(1)

    print(f"📄 Reading: {pdf_path}")
    text = extract_text(pdf_path)
    print(f"✅ Extracted {len(text):,} characters from {PdfReader(pdf_path).get_num_pages()} pages.\n")

    print("🤖 Summarising with LLaMA 3 via Groq...\n")
    summary = summarize(text)

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(summary)
    print("=" * 60)


if __name__ == "__main__":
    main()
