from dotenv import load_dotenv   
load_dotenv()

import os
from pypdf import PdfReader
from dataclasses import dataclass
from typing import List
import numpy as np
from tqdm import tqdm
from openai import OpenAI

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

MANUAL_PATH = "../data/2025_Tesla_Model_Y_Manual.pdf"
OUTPUT_EMB = "../data/chunks_embeddings.npy"
OUTPUT_META = "../data/chunks_metadata.npy"

@dataclass
class Chunk:
    page: int
    text: str

def extract_pdf_text(path: str) -> List[Chunk]:
    reader = PdfReader(path)
    chunks: List[Chunk] = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = text.strip()
        if not text:
            continue

        # 把这一页的所有文字连成一个长字符串
        text = " ".join([line.strip() for line in text.split("\n") if line.strip()])

        # 按字符数切块
        chunk_size = 800
        overlap = 200
        start = 0
        n = len(text)
        while start < n:
            end = min(start + chunk_size, n)
            chunk_text = text[start:end]
            if len(chunk_text) > 100:  # 太短就不要
                chunks.append(Chunk(page=i+1, text=chunk_text))
            if end == n:
                break
            start = end - overlap  # 有重叠，保证上下文连续

    return chunks


def embed_texts(texts: List[str], batch_size: int = 16):
    embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc="Embedding"):
        batch = texts[i:i + batch_size]
        resp = client.embeddings.create(
            model="text-embedding-3-small",
            input=batch,
        )
        for item in resp.data:
            embeddings.append(item.embedding)
    return np.array(embeddings, dtype=np.float32)

def main():
    chunks = extract_pdf_text(MANUAL_PATH)
    print(f"Total chunks: {len(chunks)}")

    texts = [c.text for c in chunks]
    embeddings = embed_texts(texts)

    np.save(OUTPUT_EMB, embeddings)

    meta = np.array([(c.page, c.text) for c in chunks], dtype=object)
    np.save(OUTPUT_META, meta)

    print("Done. Saved.")

if __name__ == "__main__":
    main()
