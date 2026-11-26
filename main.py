import os
import json
import sqlite3
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
from google import genai
from google.genai import types

app = FastAPI(
    title="JobPulse AI",
    description="Semantic Job Matching & Tool-Calling Career Agent",
    version="1.0.0"
)

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
client = genai.Client(api_key=GEMINI_API_KEY)

conn = sqlite3.connect("jobs.db", check_same_thread=False)
conn.execute("""
    CREATE TABLE IF NOT EXISTS jobs (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        title TEXT NOT NULL,
        company TEXT NOT NULL,
        location TEXT NOT NULL,
        description TEXT NOT NULL,
        embedding TEXT NOT NULL
    )
""")
conn.execute("""
    CREATE TABLE IF NOT EXISTS chat_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        session_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL
    )
""")
conn.commit()


def get_embedding(text: str) -> list[float]:
    res = client.models.embed_content(model="text-embedding-004", contents=text)
    return res.embeddings[0].values


def cosine_similarity(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a), np.array(b)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    return float(np.dot(va, vb) / denom) if denom else 0.0


class JobIn(BaseModel):
    title: str
    company: str
    location: str
    description: str


@app.get("/")
def health_check():
    return {"status": "ok", "service": "JobPulse AI"}


@app.post("/jobs")
def add_job(job: JobIn):
    emb = json.dumps(get_embedding(f"{job.title} | {job.location} | {job.description}"))
    conn.execute(
        "INSERT INTO jobs (title, company, location, description, embedding) VALUES (?, ?, ?, ?, ?)",
        (job.title, job.company, job.location, job.description, emb)
    )
    conn.commit()
    return {"status": "added", "title": job.title, "company": job.company}


def search_jobs(query: str, location: str = "") -> list[dict]:
    """Search jobs semantically by role/skills and optional location filter."""
    q_emb = get_embedding(query)
    rows = conn.execute("SELECT id, title, company, location, description, embedding FROM jobs").fetchall()
    scored = []
    for r in rows:
        if location and location.lower() not in r[3].lower():
            continue
        score = cosine_similarity(q_emb, json.loads(r[5]))
        scored.append({
            "id": r[0],
            "title": r[1],
            "company": r[2],
            "location": r[3],
            "description": r[4][:200],
            "similarity_score": round(score, 3)
        })
    scored.sort(key=lambda x: x["similarity_score"], reverse=True)
    return scored[:5]


class CareerAdvice(BaseModel):
    recommended_roles: list[str]
    missing_skills: list[str]
    action_plan: str


class ChatRequest(BaseModel):
    session_id: str = "default"
    message: str


@app.post("/agent/chat", response_model=CareerAdvice)
def career_agent(req: ChatRequest):
    history_rows = conn.execute(
        "SELECT role, content FROM chat_history WHERE session_id = ? ORDER BY id DESC LIMIT 6",
        (req.session_id,)
    ).fetchall()
    history_context = "\n".join(f"{r[0]}: {r[1]}" for r in reversed(history_rows))
    prompt = f"Previous context:\n{history_context}\n\nUser message: {req.message}" if history_context else req.message

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=(
                "You are JobPulse AI, a career and job-matching assistant. "
                "Always call search_jobs to retrieve matching roles before giving structured recommendations."
            ),
            tools=[search_jobs],
            response_mime_type="application/json",
            response_schema=CareerAdvice,
        )
    )

    conn.execute("INSERT INTO chat_history (session_id, role, content) VALUES (?, ?, ?)", (req.session_id, "user", req.message))
    conn.execute("INSERT INTO chat_history (session_id, role, content) VALUES (?, ?, ?)", (req.session_id, "assistant", response.text))
    conn.commit()
    return json.loads(response.text)
