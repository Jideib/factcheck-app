import os
import time
import uuid
import json
import asyncio
import threading
import secrets
import sqlite3
from typing import Optional, Dict, Any, List

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Depends, status
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from pydantic import BaseModel

from google import genai
from google.genai import types
from groq import Groq
from telegram import Update
from telegram.ext import Application, MessageHandler, ContextTypes, filters
from telegram.request import HTTPXRequest

load_dotenv()

# ---------------------------------------------------------------------------
# 1. Configuration & Client Setup
# ---------------------------------------------------------------------------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
GROQ_API_KEY = os.environ.get("GROQ_API_KEY")
TELEGRAM_BOT_TOKEN = os.environ.get("TELEGRAM_BOT_TOKEN")
EDITOR_USER = os.environ.get("EDITOR_USER", "editor")
EDITOR_PASS = os.environ.get("EDITOR_PASS", "factcheck2027")
DB_PATH = os.environ.get("DB_PATH", "factcheck.db")

if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY must be set in your .env file.")

gemini_client = genai.Client(api_key=GEMINI_API_KEY)
groq_client = Groq(api_key=GROQ_API_KEY) if GROQ_API_KEY else None

GEMINI_MODEL = "gemini-2.5-flash"
GROQ_MODEL = "openai/gpt-oss-120b"
PROMPT_FILE = "system_prompt.txt"


def get_system_prompt() -> str:
    default_prompt = """
    You are an objective Fact-Checking Verification Agent.
    Operate exclusively in two languages: "English" and "Nigerian Pidgin".
    
    1. Detect if the user's input claim is in "English" or "Nigerian Pidgin".
    2. Verify factual accuracy using Google Search Grounding.
    3. Return a STRICT JSON object:
    {
      "verdict": "TRUE" | "FALSE" | "MISLEADING" | "UNVERIFIED",
      "language_detected": "English" | "Nigerian Pidgin",
      "explanation_english": "<Explanation in clear standard English>",
      "explanation_pidgin": "<Explanation in natural Nigerian Pidgin>",
      "sources": ["<url1>", "<url2>"]
    }
    """
    if os.path.exists(PROMPT_FILE):
        with open(PROMPT_FILE, "r", encoding="utf-8") as f:
            return f.read().strip()
    return default_prompt


# ---------------------------------------------------------------------------
# 2. SQLite Database & Storage
# ---------------------------------------------------------------------------
def get_db_connection():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS claims (
            id TEXT PRIMARY KEY,
            claim_text TEXT NOT NULL,
            normalized_text TEXT NOT NULL,
            source_channel TEXT NOT NULL,
            chat_id INTEGER,
            status TEXT NOT NULL DEFAULT 'processing',
            draft_json TEXT,
            created_at REAL NOT NULL
        )
    """)
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_norm_text ON claims(normalized_text);")
    cursor.execute("CREATE INDEX IF NOT EXISTS idx_status ON claims(status);")
    conn.commit()
    conn.close()


init_db()
DB_LOCK = threading.Lock()


def normalize_text(text: str) -> str:
    return " ".join(text.lower().strip().split())


def find_cached_claim(text: str) -> Optional[dict]:
    norm = normalize_text(text)
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute(
        "SELECT * FROM claims WHERE normalized_text = ? ORDER BY created_at DESC LIMIT 1",
        (norm,)
    )
    row = cursor.fetchone()
    conn.close()
    if row:
        return {
            "id": row["id"],
            "text": row["claim_text"],
            "source_channel": row["source_channel"],
            "chat_id": row["chat_id"],
            "status": row["status"],
            "draft": json.loads(row["draft_json"]) if row["draft_json"] else None,
            "created_at": row["created_at"]
        }
    return None


def add_claim(text: str, source_channel: str, chat_id: Optional[int] = None) -> dict:
    cid = str(uuid.uuid4())[:8]
    norm = normalize_text(text)
    created_at = time.time()
    with DB_LOCK:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            """
            INSERT INTO claims (id, claim_text, normalized_text, source_channel, chat_id, status, draft_json, created_at)
            VALUES (?, ?, ?, ?, ?, 'processing', NULL, ?)
            """,
            (cid, text.strip(), norm, source_channel, chat_id, created_at)
        )
        conn.commit()
        conn.close()

    return {
        "id": cid,
        "text": text.strip(),
        "source_channel": source_channel,
        "chat_id": chat_id,
        "status": "processing",
        "draft": None,
        "created_at": created_at
    }


def get_claim(cid: str) -> Optional[dict]:
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM claims WHERE id = ?", (cid,))
    row = cursor.fetchone()
    conn.close()
    if row:
        return {
            "id": row["id"],
            "text": row["claim_text"],
            "source_channel": row["source_channel"],
            "chat_id": row["chat_id"],
            "status": row["status"],
            "draft": json.loads(row["draft_json"]) if row["draft_json"] else None,
            "created_at": row["created_at"]
        }
    return None


def update_claim_draft(cid: str, draft: dict, status: str = "pending_review"):
    with DB_LOCK:
        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE claims SET draft_json = ?, status = ? WHERE id = ?",
            (json.dumps(draft), status, cid)
        )
        conn.commit()
        conn.close()


def set_claim_status(cid: str, status: str, custom_eng: Optional[str] = None, custom_pidgin: Optional[str] = None):
    with DB_LOCK:
        claim = get_claim(cid)
        if not claim:
            return None
        draft = claim.get("draft") or {}
        if custom_eng:
            draft["explanation_english"] = custom_eng
        if custom_pidgin:
            draft["explanation_pidgin"] = custom_pidgin

        conn = get_db_connection()
        cursor = conn.cursor()
        cursor.execute(
            "UPDATE claims SET status = ?, draft_json = ? WHERE id = ?",
            (status, json.dumps(draft), cid)
        )
        conn.commit()
        conn.close()
        return claim


# ---------------------------------------------------------------------------
# 3. Grounded Verification
# ---------------------------------------------------------------------------
def execute_grounded_verification(claim_text: str) -> dict:
    start_time = time.time()
    system_instruction = get_system_prompt()
    user_prompt = (
        f'Fact-check this claim using Google Search. '
        f'Return ONLY valid JSON with no markdown or backticks.\n\n'
        f'Claim: "{claim_text}"'
    )

    try:
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.1
        )
        response = gemini_client.models.generate_content(
            model=GEMINI_MODEL,
            contents=user_prompt,
            config=config
        )

        raw_text = response.text.strip()
        # Strip markdown fences if model adds them despite instruction
        if raw_text.startswith("```"):
            raw_text = raw_text.split("```")[1]
            if raw_text.startswith("json"):
                raw_text = raw_text[4:]
        raw_text = raw_text.strip()

        data = json.loads(raw_text)

        # Extract grounding sources from metadata
        sources = []
        try:
            candidates = response.candidates
            if candidates and candidates[0].grounding_metadata:
                metadata = candidates[0].grounding_metadata
                if hasattr(metadata, 'grounding_chunks') and metadata.grounding_chunks:
                    for chunk in metadata.grounding_chunks:
                        if hasattr(chunk, 'web') and chunk.web and chunk.web.uri:
                            sources.append(chunk.web.uri)
        except Exception as meta_err:
            print(f"[Grounding metadata parse error] {meta_err}")

        if sources:
            data["sources"] = list(dict.fromkeys(sources))  # deduplicate preserving order

        data["search_grounded"] = len(sources) > 0
        data["_latency"] = round(time.time() - start_time, 2)
        print(f"[Gemini] Verdict: {data.get('verdict')} | Grounded: {data['search_grounded']} | Sources: {len(data.get('sources', []))}")
        return data

    except json.JSONDecodeError as je:
        print(f"[Gemini JSON parse error] {je} | Raw: {response.text[:200]}")
    except Exception as e:
        print(f"[Gemini Verification Error] {e}")

    # Groq fallback
    if groq_client:
        try:
            completion = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {"role": "system", "content": system_instruction},
                    {"role": "user", "content": f'Claim: "{claim_text}"\n\nReturn ONLY valid JSON.'}
                ],
                response_format={"type": "json_object"},
                temperature=0.1
            )
            data = json.loads(completion.choices[0].message.content)
            data["sources"] = []
            data["search_grounded"] = False
            data["_latency"] = round(time.time() - start_time, 2)
            print(f"[Groq fallback] Verdict: {data.get('verdict')}")
            return data
        except Exception as groq_err:
            print(f"[Groq Error] {groq_err}")

    return {
        "verdict": "UNVERIFIED",
        "language_detected": "English",
        "explanation_english": "Unable to verify this claim automatically at this time.",
        "explanation_pidgin": "We no fit verify this matter right now.",
        "contradiction": "",
        "sources": [],
        "search_grounded": False,
        "_latency": round(time.time() - start_time, 2)
    }

def background_triage_task(claim_id: str, claim_text: str):
    draft = execute_grounded_verification(claim_text)
    update_claim_draft(claim_id, draft, "pending_review")


# ---------------------------------------------------------------------------
# 4. Telegram Worker
# ---------------------------------------------------------------------------
telegram_app: Optional[Application] = None
telegram_loop: Optional[asyncio.AbstractEventLoop] = None
telegram_online = False


async def handle_tg_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    if not update.message or not update.message.text:
        return
    text = update.message.text
    chat_id = update.effective_chat.id

    cached = find_cached_claim(text)
    if cached and cached["status"] in ["approved", "pending_review"]:
        d = cached.get("draft") or {}
        is_pidgin = d.get("language_detected") == "Nigerian Pidgin"
        exp = d.get("explanation_pidgin") if is_pidgin else d.get("explanation_english")
        
        await update.message.reply_text(
            f"⚡ *Known Claim (Cached)*\n"
            f"Verdict: *{d.get('verdict', cached['status'])}*\n\n"
            f"{exp or ''}",
            parse_mode="Markdown"
        )
        return

    claim = add_claim(text=text, source_channel="Telegram", chat_id=chat_id)
    await update.message.reply_text(
        f"🔎 *Claim Received* (Ref: `{claim['id']}`)\n\n"
        "We dey verify am with live sources now. Newsroom go approve am soon.\n"
        "_Verification in progress._",
        parse_mode="Markdown"
    )
    threading.Thread(target=background_triage_task, args=(claim["id"], text), daemon=True).start()


def run_telegram_worker():
    global telegram_app, telegram_loop, telegram_online
    if not TELEGRAM_BOT_TOKEN:
        return
    try:
        telegram_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(telegram_loop)
        
        req = HTTPXRequest(
            connect_timeout=60.0,
            read_timeout=60.0,
            write_timeout=60.0,
            pool_timeout=60.0
        )
        telegram_app = Application.builder().token(TELEGRAM_BOT_TOKEN).request(req).build()
        telegram_app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_tg_message))

        telegram_loop.run_until_complete(telegram_app.initialize())
        telegram_loop.run_until_complete(telegram_app.start())
        telegram_loop.run_until_complete(telegram_app.updater.start_polling(drop_pending_updates=True))
        telegram_online = True
        print("✅ [Telegram Worker] Connected and polling.")
        telegram_loop.run_forever()
    except Exception as e:
        telegram_online = False
        print(f"⚠️ [Telegram Warning] Service offline: {e}")


def send_telegram_dispatch(chat_id: int, message: str):
    if not telegram_online or not telegram_app or not telegram_loop:
        return
    asyncio.run_coroutine_threadsafe(
        telegram_app.bot.send_message(chat_id=chat_id, text=message, parse_mode="Markdown"),
        telegram_loop
    )


# ---------------------------------------------------------------------------
# 5. FastAPI Endpoints
# ---------------------------------------------------------------------------
app = FastAPI(title="FactCheck Gateway")
security = HTTPBasic()


def authenticate_editor(credentials: HTTPBasicCredentials = Depends(security)):
    is_user_ok = secrets.compare_digest(credentials.username, EDITOR_USER)
    is_pass_ok = secrets.compare_digest(credentials.password, EDITOR_PASS)
    if not (is_user_ok and is_pass_ok):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect credentials",
            headers={"WWW-Authenticate": "Basic"}
        )
    return credentials.username


class ClaimSubmission(BaseModel):
    claim_text: str


class ApprovalDecision(BaseModel):
    decision: str
    custom_explanation_english: Optional[str] = None
    custom_explanation_pidgin: Optional[str] = None


if os.path.isdir("static"):
    app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def get_public_portal():
    if os.path.exists("static/index.html"):
        return FileResponse("static/index.html")
    return HTMLResponse("<h2>FactCheck Portal Online</h2><p>Visit /admin for the editorial desk.</p>")


@app.get("/admin")
@app.get("/editor")
def get_editor_portal(username: str = Depends(authenticate_editor)):
    if os.path.exists("static/editor.html"):
        return FileResponse("static/editor.html")
    return HTMLResponse("<h3>Editor template (static/editor.html) not found.</h3>", status_code=404)


@app.post("/api/submit")
def submit_claim_api(data: ClaimSubmission):
    if not data.claim_text.strip():
        raise HTTPException(status_code=400, detail="Claim text required")

    cached = find_cached_claim(data.claim_text)
    if cached and cached["status"] in ["approved", "rejected"]:
        d = cached.get("draft") or {}
        is_pidgin = d.get("language_detected") == "Nigerian Pidgin"
        exp = d.get("explanation_pidgin") if is_pidgin else d.get("explanation_english")
        return {
            "status": "cached",
            "claim_id": cached["id"],
            "verdict": d.get("verdict", cached["status"]),
            "explanation": exp
        }

    claim = add_claim(text=data.claim_text, source_channel="Web")
    threading.Thread(target=background_triage_task, args=(claim["id"], data.claim_text), daemon=True).start()
    return {"status": "submitted", "claim_id": claim["id"]}


@app.get("/api/claim/{claim_id}")
def get_claim_status_api(claim_id: str):
    claim = get_claim(claim_id)
    if not claim:
        raise HTTPException(status_code=404, detail="Claim not found")
    
    draft = claim.get("draft")
    
    # Show draft to public once it exists, regardless of review status
    # But label it clearly so they know review is pending
    if draft and claim["status"] == "pending_review":
        draft["_pending_review"] = True
    
    return {
        "id": claim["id"],
        "status": claim["status"],
        "source": claim["source_channel"],
        "draft": draft
    }


@app.get("/api/editor/queue")
def get_queue_api(username: str = Depends(authenticate_editor)):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM claims WHERE status = 'pending_review' ORDER BY created_at DESC")
    rows = cursor.fetchall()
    conn.close()

    return [
        {
            "id": r["id"],
            "text": r["claim_text"],
            "source": r["source_channel"],
            "status": r["status"],
            "created_at": r["created_at"],
            "draft": json.loads(r["draft_json"]) if r["draft_json"] else None
        }
        for r in rows
    ]


@app.get("/api/editor/history")
def get_editor_history_api(username: str = Depends(authenticate_editor)):
    conn = get_db_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM claims WHERE status IN ('approved', 'rejected') ORDER BY created_at DESC LIMIT 100")
    rows = cursor.fetchall()
    conn.close()

    return [
        {
            "id": r["id"],
            "text": r["claim_text"],
            "source": r["source_channel"],
            "status": r["status"],
            "created_at": r["created_at"],
            "draft": json.loads(r["draft_json"]) if r["draft_json"] else None
        }
        for r in rows
    ]


@app.post("/api/editor/decide/{claim_id}")
def decide_claim_api(claim_id: str, payload: ApprovalDecision, username: str = Depends(authenticate_editor)):
    claim = get_claim(claim_id)
    if not claim:
        raise HTTPException(status_code=404, detail="Claim not found")

    new_status = "approved" if payload.decision == "approve" else "rejected"
    set_claim_status(
        claim_id, 
        new_status, 
        custom_eng=payload.custom_explanation_english,
        custom_pidgin=payload.custom_explanation_pidgin
    )
    updated_claim = get_claim(claim_id)

    if updated_claim["source_channel"] == "Telegram" and updated_claim["chat_id"] and updated_claim["draft"]:
        d = updated_claim["draft"]
        is_pidgin = d.get("language_detected") == "Nigerian Pidgin"
        chosen_exp = d.get("explanation_pidgin") if is_pidgin else d.get("explanation_english")

        if new_status == "approved":
            sources_str = "\n".join([f"• {s}" for s in d.get("sources", [])]) or "Live Grounded Search"
            v_msg = (
                f"🔍 *VERDICT: {d.get('verdict')}*\n"
                f"━━━━━━━━━━━━━━━━━━━━━\n"
                f"{chosen_exp}\n\n"
                f"📎 *Sources:*\n{sources_str}\n"
                f"━━━━━━━━━━━━━━━━━━━━━\n"
                f"_Approved by Editorial Desk_"
            )
        else:
            v_msg = (
                "❌ *FactCheck Update:* We no fit confirm this tori and we don close am."
                if is_pidgin else
                "❌ *FactCheck Update:* Your claim could not be substantiated and has been closed."
            )

        send_telegram_dispatch(updated_claim["chat_id"], v_msg)

    return {"status": "decision_recorded", "new_status": new_status}


if __name__ == "__main__":
    import uvicorn
    t_worker = threading.Thread(target=run_telegram_worker, daemon=True)
    t_worker.start()
    uvicorn.run(app, host="0.0.0.0", port=7860)