from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# 加载 embedding 数据
EMB_PATH = "../data/chunks_embeddings.npy"
META_PATH = "../data/chunks_metadata.npy"

embeddings = np.load(EMB_PATH)
metadata = np.load(META_PATH, allow_pickle=True)

# 归一化，方便余弦相似度
emb_norm = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

app = FastAPI()

# 开放 CORS 让手机 App 能访问
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # dev 阶段全开
    allow_methods=["*"],
    allow_headers=["*"],
)

class AskRequest(BaseModel):
    question: str

class AskResponse(BaseModel):
    answer: str
    references: list

def retrieve_chunks(query, top_k=5):
    # embedding query
    q_emb_resp = client.embeddings.create(
        model="text-embedding-3-small",
        input=[query]
    )
    q_emb = np.array(q_emb_resp.data[0].embedding, dtype=np.float32)
    q_emb = q_emb / np.linalg.norm(q_emb)

    # 余弦相似度
    scores = emb_norm @ q_emb
    idx = np.argsort(-scores)[:top_k]

    results = []
    for i in idx:
        page, text = metadata[i]
        results.append({
            "page": int(page),
            "text": text,
            "score": float(scores[i])
        })
    return results

def call_llm(question, context):
    resp = client.chat.completions.create(
        model="gpt-4.1-mini",
        messages=[
            {
                "role": "system",
                "content": "你是一个严格根据特斯拉官方手册回答的助手，不允许编造信息。"
            },
            {
                "role": "user",
                "content": f"""
用户问题：{question}

以下是手册中最相关的内容：
{context}

请根据这些内容，用清晰简洁的中文回答问题。
如果手册里没有，就直接告诉我没有相关信息。
"""
            }
        ],
        temperature=0.2
    )
    return resp.choices[0].message.content

@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    chunks = retrieve_chunks(req.question)
    context = ""
    for i, c in enumerate(chunks):
        context += f"【片段{i+1}：第{c['page']}页】\n{c['text']}\n\n"

    answer = call_llm(req.question, context)
    return AskResponse(answer=answer, references=chunks)
