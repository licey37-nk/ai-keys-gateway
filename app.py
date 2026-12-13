import os
import io
import csv
import json
import time
import uuid
import hashlib
import html as _html
import secrets
import threading
from typing import Optional, List, Dict, Any
from datetime import datetime, timezone
from collections import defaultdict
from supabase import create_client, Client

import spaces

# ---------- ZeroGPU: функция для стартовой проверки сканера HF ----------
# Сканер ZeroGPU ищет @spaces.GPU-функцию, привязанную к событию Gradio.
# Стаб объявлен в самом начале файла и привязан к ВИДИМОЙ кнопке внутри
# свёрнутого аккордеона (скрытые компоненты могут вырезаться из графа событий).
@spaces.GPU
def gpu_probe() -> str:
    return "✅ ZeroGPU активен"

import httpx
import gradio as gr
from fastapi import FastAPI, Request, HTTPException, Header
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# ---------- CONFIG ----------
LOCK = threading.RLock()
UI_BUILD_ERROR = None
OUTPUT_MULTIPLIER = 10.0
PRICE_PER_1K = float(os.environ.get("PRICE_PER_1K", "2"))
TG_BOT_TOKEN = os.environ.get("TG_BOT_TOKEN", "")
TG_CHAT_ID = os.environ.get("TG_CHAT_ID", "")

CACHE_TTL = 300
CACHE_MAX = 100
RESPONSE_CACHE: Dict[str, Any] = {}
SRC_NOTIFY_TS: Dict[str, float] = {}
KEY_IPS: Dict[str, Dict[str, float]] = defaultdict(dict)

BASE_URL_PUBLIC = os.environ.get("SPACE_HOST", "localhost")
if not BASE_URL_PUBLIC.startswith("http"):
    BASE_URL_PUBLIC = f"https://{BASE_URL_PUBLIC}"

SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY")

if SUPABASE_URL and SUPABASE_KEY:
    supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)
else:
    supabase = None
    print("WARNING: Supabase не настроен. Используется локальный файл.")

# ---------- ТАБЛИЦА КОЭФФИЦИЕНТОВ (С наценкой 20%) ----------
MODEL_COEFFICIENTS = {
    "deepseek-flash": 1.2, "ling-3.1-flash-1019": 1.4, "claude-haiku-5.5": 1.9,
    "gpt-6-luna": 1.9, "mimo-v2.6-flash": 2.8, "qwen3.8-flash": 3.0,
    "qwen3.8-omni-flash": 3.0, "glm-5.3-flash": 3.0, "minimax-m3.1-flash": 3.0,
    "minimax-m3.1-flash-preview": 3.0,
    "gpt-5.6-luna": 4.0, "glm-4.6v": 5.0, "minimax-m3": 6.0,
    "minimax-m2.5": 6.0, "minimax-m2.7": 6.0, "mimo-v2.6-pro": 8.4,
    "longcat-2.0": 9.2, "qwen3-coder-next": 9.4, "minimax-m2.1": 9.6,
    "glm-5.3-flashx": 12.0, "kimi-k2.5": 12.0, "deepseek-v4-pro": 13.2,
    "mistral-large-4": 13.2, "gpt-5.4-mini": 14.4, "gemini-3.8-flash-high": 14.4,
    "minimax-m4": 15.6, "hy4-preview": 15.6, "kimi-k2.8-preview": 18.0,
    "kimi-k2.7": 18.0, "kimi-k2.6": 18.0, "kimi-k2.7-code": 18.0,
    "gpt-6.1-terra": 19.2, "hy4": 19.2, "glm-5.4": 27.6,
    "glm-5.2": 27.6, "glm-5.3": 27.6, "gemini-4-hydrogen": 30.0,
    "qwen4-max": 30.0, "mistral-medium-3-5": 30.0, "claude-sonnet-5.5": 39.6,
    "claude-sonnet-5": 39.6, "gpt-6.2-sol": 39.6, "gpt-6.1-sol": 39.6,
    "gpt-6-sol": 39.6, "qwen3.8-max-0902": 39.6, "qwen3.8-max": 39.6,
    "kimi-k3.1-pro": 39.6, "kimi-k3": 60.0, "grok-4.7": 78.0,
    "claude-opus-5.5": 79.2, "claude-fable-5.2": 159.6, "gpt-6.3-astra": 159.6,
}

# ---------- STORAGE & SECURITY ----------
def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()

def _default_data() -> Dict[str, Any]:
    pwd = os.environ.get("ADMIN_PASSWORD", secrets.token_urlsafe(12))
    print("[INIT] Admin password generated. Set ADMIN_PASSWORD env var to control it.")
    return {
        "sources": [],
        "subkeys": [],
        "promos": {},
        "request_log": [],
        "admin_password_hash": hash_password(pwd),
    }

def load_data() -> Dict[str, Any]:
    with LOCK:
        if supabase:
            try:
                res = supabase.table("gateway_data").select("data").eq("id", 1).execute()
                if res.data and len(res.data) > 0:
                    return res.data[0]["data"]
                else:
                    d = _default_data()
                    save_data(d)
                    return d
            except Exception as e:
                print(f"Supabase load error: {e}")
                raise HTTPException(status_code=500, detail=f"База данных (Supabase) временно недоступна: {type(e).__name__}. "
                                    f"Проверьте секреты SUPABASE_URL и SUPABASE_KEY в Settings → Variables and secrets этого Space и повторите через минуту.")
        else:
            if not os.path.exists("keys_db.json"):
                d = _default_data()
                with open("keys_db.json", "w") as f:
                    json.dump(d, f)
                return d
            with open("keys_db.json", "r") as f:
                return json.load(f)

def save_data(d: Dict[str, Any]) -> None:
    with LOCK:
        if supabase:
            try:
                supabase.table("gateway_data").upsert({"id": 1, "data": d}).execute()
            except Exception as e:
                print(f"Supabase save error: {e}")
        else:
            with open("keys_db.json", "w") as f:
                json.dump(d, f, ensure_ascii=False, indent=2)

def _log_request(d: Dict[str, Any], key: str, model: str, t_in: int, t_out: int, billed: int, status: str) -> None:
    log = d.setdefault("request_log", [])
    log.append({
        "ts": datetime.now(timezone.utc).isoformat(),
        "key": mask_key(key), "model": model,
        "in": int(t_in), "out": int(t_out), "billed": int(billed),
        "status": status,
    })
    if len(log) > 300:
        del log[:-300]

def mask_key(key: str) -> str:
    if not key:
        return ""
    return key if len(key) <= 16 else key[:12] + "…" + key[-4:]

# ---------- HELPERS ----------
def gen_key() -> str:
    return "sk-aikeys-" + secrets.token_hex(16)

def find_subkey(d: Dict[str, Any], key: str) -> Optional[Dict[str, Any]]:
    for k in d["subkeys"]:
        if k["key"] == key:
            return k
    return None

def subkey_remaining(k: Dict[str, Any]) -> int:
    return max(0, int(k["limit"]) - int(k["used"]))

def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, len(str(text)) // 4)

def source_remaining(s: Dict[str, Any]) -> int:
    return max(0, int(s["total_tokens"]) - int(s["used_tokens"]) - int(s.get("allocated_tokens", 0)))

def clean_base_url(url: str) -> str:
    url = url.strip().rstrip("/")
    if url.endswith("/v1/chat/completions"):
        url = url[:-len("/v1/chat/completions")].rstrip("/")
    elif url.endswith("/chat/completions"):
        url = url[:-len("/chat/completions")].rstrip("/")
    elif url.endswith("/v1"):
        url = url[:-3].rstrip("/")
    return url

def validate_base_url(url: str) -> Optional[str]:
    u = (url or "").strip()
    low = u.lower().rstrip("/")
    ok_suffix = low.endswith("/v1/chat/completions") or low.endswith("/chat/completions") or low.endswith("/v1") or "/" not in low.split("://")[-1]
    if not u.startswith(("http://", "https://")) or not ok_suffix:
        return "❌ Base URL должен быть вида https://host, https://host/v1 или https://host/v1/chat/completions"
    return None

def src_supports_model(s: Dict[str, Any], model: Optional[str]) -> bool:
    allowed = (s.get("allowed_models") or "").strip()
    if not allowed or allowed.lower() == "all":
        return True
    if not model:
        return True
    return model in [m.strip() for m in allowed.split(",") if m.strip()]

def subkey_blocked(sk: Dict[str, Any]) -> int:
    until = float(sk.get("blocked_until") or 0)
    return max(0, int(until - time.time()))

def register_key_error(d: Dict[str, Any], sk: Dict[str, Any]) -> None:
    sk["err_count"] = int(sk.get("err_count", 0)) + 1
    if sk["err_count"] >= 5:
        sk["blocked_until"] = time.time() + 900
        sk["err_count"] = 0
        print(f"[GUARD] Key {mask_key(sk['key'])} blocked for 15 minutes after 5 consecutive errors")

def register_key_success(d: Dict[str, Any], sk: Dict[str, Any]) -> None:
    if sk.get("err_count"):
        sk["err_count"] = 0

def register_key_ip(request: Request, d: Dict[str, Any], sk: Dict[str, Any]) -> bool:
    ip = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip() or (request.client.host if request.client else "unknown")
    now = time.time()
    hits = KEY_IPS[sk["key"]]
    hits[ip] = now
    for k in [k for k, ts in hits.items() if now - ts > 60]:
        del hits[k]
    if len(hits) > 10:
        sk["blocked_until"] = now + 900
        KEY_IPS[sk["key"]] = {}
        print(f"[GUARD] Key {mask_key(sk['key'])} blocked: used from >10 IPs in 60s")
        return True
    return False

def cache_get(model: str, messages: Any) -> Optional[Dict[str, Any]]:
    digest = hashlib.sha256(json.dumps({"m": model, "msgs": messages}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    entry = RESPONSE_CACHE.get(digest)
    if not entry:
        return None
    ts, data = entry
    if time.time() - ts > CACHE_TTL:
        RESPONSE_CACHE.pop(digest, None)
        return None
    return data

def cache_put(model: str, messages: Any, data: Dict[str, Any]) -> None:
    digest = hashlib.sha256(json.dumps({"m": model, "msgs": messages}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    RESPONSE_CACHE[digest] = (time.time(), json.loads(json.dumps(data, ensure_ascii=False)))
    while len(RESPONSE_CACHE) > CACHE_MAX:
        oldest = min(RESPONSE_CACHE, key=lambda k: RESPONSE_CACHE[k][0])
        RESPONSE_CACHE.pop(oldest, None)

def tg_notify(text: str) -> None:
    if not TG_BOT_TOKEN or not TG_CHAT_ID:
        return
    def _send():
        try:
            httpx.post(
                f"https://api.telegram.org/bot{TG_BOT_TOKEN}/sendMessage",
                json={"chat_id": TG_CHAT_ID, "text": text}, timeout=10.0,
            )
        except Exception as e:
            print(f"TG notify error: {e}")
    threading.Thread(target=_send, daemon=True).start()

def notify_donor_low_balance(src: Dict[str, Any]) -> None:
    total = int(src["total_tokens"])
    if total <= 0:
        return
    rem = source_remaining(src)
    now = time.time()
    if rem >= total * 0.1 or now - SRC_NOTIFY_TS.get(src["id"], 0) < 3600:
        return
    SRC_NOTIFY_TS[src["id"]] = now
    tg_notify(f"⚠️ AI Keys Gateway: донор '{src.get('label', src['id'])}' исчерпал более 90% баланса. Остаток: {rem} из {total} токенов.")

# ---------- FASTAPI API ----------
api = FastAPI(title="AI Keys Gateway")
_default_origins = "https://licey37-nk.github.io,http://localhost:3000,http://127.0.0.1:5500"
ALLOWED_ORIGINS = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", _default_origins).split(",") if o.strip()]
if "https://licey37-nk.github.io" not in ALLOWED_ORIGINS:
    ALLOWED_ORIGINS.append("https://licey37-nk.github.io")
if not ALLOWED_ORIGINS:
    ALLOWED_ORIGINS = ["*"]
api.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["*"], allow_headers=["*"])

def _auth_key(authorization: Optional[str]) -> str:
    if not authorization:
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    parts = authorization.split()
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return authorization.strip()

def _clean_token(raw: str) -> str:
    return "".join((raw or "").split()).strip("`'\"")

@api.get("/api/check")
async def api_check(key: str = "", authorization: Optional[str] = Header(None)):
    d = load_data()
    raw_token = key or _auth_key(authorization)
    token = _clean_token(raw_token)
    sk = find_subkey(d, token)
    if not sk:
        raise HTTPException(status_code=401, detail="Invalid API key")
    blocked_for = subkey_blocked(sk)
    if blocked_for > 0:
        raise HTTPException(status_code=429, detail=f"Key temporarily blocked, retry in {blocked_for // 60 + 1} min")
    rem = subkey_remaining(sk)
    if rem <= 0:
        raise HTTPException(status_code=402, detail="Token limit exceeded")
    return {
        "status": "ok", "remaining": rem, "limit": int(sk["limit"]),
        "used": int(sk["used"]), "model": sk.get("model", "all"),
        "active": sk.get("active", True),
        "created": sk.get("created", "")
    }

@api.post("/api/redeem")
async def api_redeem(request: Request):
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")
    token = _clean_token(body.get("key", ""))
    code = str(body.get("code", "")).strip().upper()
    d = load_data()
    sk = find_subkey(d, token)
    if not sk:
        raise HTTPException(status_code=401, detail="Invalid API key")
    promo = (d.get("promos") or {}).get(code)
    if not promo:
        raise HTTPException(status_code=404, detail="Промокод не найден")
    if promo.get("used_by"):
        raise HTTPException(status_code=409, detail="Промокод уже активирован")
    promo["used_by"] = mask_key(sk["key"])
    promo["used_at"] = datetime.now(timezone.utc).isoformat()
    sk["limit"] = int(sk["limit"]) + int(promo["amount"])
    if sk.get("active") is False and subkey_remaining(sk) > 0:
        sk["active"] = True
    save_data(d)
    return {"status": "ok", "added": int(promo["amount"]), "remaining": subkey_remaining(sk)}

@api.get("/api/stats")
async def api_stats():
    d = load_data()
    total_keys = len(d["subkeys"])
    active_keys = sum(1 for k in d["subkeys"] if k.get("active", True) and subkey_remaining(k) > 0)
    total_used = sum(int(k["used"]) for k in d["subkeys"])
    return {
        "total_keys": total_keys, "active_keys": active_keys,
        "total_tokens_processed": total_used, "sources_count": len(d["sources"]),
        "ui_build_error": (UI_BUILD_ERROR[-600:] if UI_BUILD_ERROR else None)
    }

@api.get("/api/models")
async def api_models():
    items = [{"id": m, "coefficient": c} for m, c in MODEL_COEFFICIENTS.items()]
    items.sort(key=lambda x: x["coefficient"])
    return {"object": "list", "data": items}

@api.get("/v1/models")
async def list_models(authorization: Optional[str] = Header(None)):
    d = load_data()
    key = _auth_key(authorization)
    sk = find_subkey(d, key)
    if not sk or not sk.get("active", True):
        raise HTTPException(status_code=401, detail="Invalid API key")
    if subkey_remaining(sk) <= 0:
        raise HTTPException(status_code=402, detail="Token limit exceeded")

    allowed = sk.get("model") or "all"
    if allowed == "all":
        model_ids = list(MODEL_COEFFICIENTS.keys())
    else:
        model_ids = [allowed] if allowed in MODEL_COEFFICIENTS else []
    data = [{"id": m, "object": "model", "owned_by": "gateway", "coefficient": MODEL_COEFFICIENTS[m]} for m in model_ids]
    return {"object": "list", "data": data}

@api.post("/v1/chat/completions")
async def chat_completions(request: Request, authorization: Optional[str] = Header(None)):
    d = load_data()
    key = _auth_key(authorization)
    sk = find_subkey(d, key)
    if not sk or not sk.get("active", True):
        raise HTTPException(status_code=401, detail="Invalid API key")
    blocked_for = subkey_blocked(sk)
    if blocked_for > 0:
        raise HTTPException(status_code=429, detail=f"Key temporarily blocked, retry in {blocked_for // 60 + 1} min")
    if register_key_ip(request, d, sk):
        save_data(d)
        raise HTTPException(status_code=429, detail="Key temporarily blocked: usage from too many IPs")
    if subkey_remaining(sk) <= 0:
        raise HTTPException(status_code=402, detail="Token limit exceeded")

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    req_model = body.get("model", "deepseek-flash")
    if req_model not in MODEL_COEFFICIENTS:
        register_key_error(d, sk)
        save_data(d)
        raise HTTPException(status_code=403, detail=f"Model '{req_model}' not allowed.")

    allowed = sk.get("model") or "all"
    if allowed != "all" and req_model != allowed:
        register_key_error(d, sk)
        save_data(d)
        raise HTTPException(status_code=403, detail=f"Model '{req_model}' not allowed. Allowed: {allowed}")

    stream = bool(body.get("stream", False))
    messages = body.get("messages", [])
    if stream:
        body["stream_options"] = {"include_usage": True}

    remaining = subkey_remaining(sk)
    coeff = MODEL_COEFFICIENTS.get(req_model, 1.0)
    est_in = sum(estimate_tokens(m.get("content", "")) for m in messages)
    affordable_out = int(max(0, remaining - est_in * coeff) / (coeff * OUTPUT_MULTIPLIER))
    if affordable_out < 100:
        raise HTTPException(status_code=402, detail="Insufficient balance for generation (less than ~100 output tokens left)")
    try:
        req_max = int(body.get("max_tokens") or 0)
    except Exception:
        req_max = 0
    if req_max <= 0 or req_max > affordable_out:
        body["max_tokens"] = affordable_out

    bound_source_id = sk.get("source_id")

    def _pick_src(exclude_ids=None):
        exclude_ids = exclude_ids or set()
        if bound_source_id:
            pool = [s for s in d["sources"] if s["id"] == bound_source_id
                    and s["id"] not in exclude_ids and source_remaining(s) > 0
                    and src_supports_model(s, req_model)]
        else:
            pool = [s for s in d["sources"] if s["id"] not in exclude_ids
                    and source_remaining(s) > 10000
                    and src_supports_model(s, req_model)]
        if not pool:
            return None
        pool.sort(key=lambda s: (-int(s.get("priority", 0)), -source_remaining(s)))
        return pool[0]

    if not stream and not body.get("no_cache"):
        cached = cache_get(req_model, messages)
        if cached is not None:
            with LOCK:
                cur = load_data()
                sk2 = find_subkey(cur, sk["key"])
                if sk2:
                    register_key_success(cur, sk2)
                    _log_request(cur, sk["key"], req_model, 0, 0, 0, "cache")
                    save_data(cur)
            return JSONResponse(content=dict(cached, cached=True))

    src = _pick_src()
    if not src:
        raise HTTPException(status_code=503, detail="No available upstream source")

    upstream_url = clean_base_url(src["base_url"]) + "/v1/chat/completions"
    headers = {"Authorization": f"Bearer {src['api_key']}", "Content-Type": "application/json"}

    if not stream:
        tried_ids = set()
        last_resp = None
        while True:
            src = _pick_src(exclude_ids=tried_ids)
            if not src:
                if last_resp is not None:
                    return JSONResponse(status_code=last_resp.status_code, content=last_resp.json())
                raise HTTPException(status_code=503, detail="No available upstream source")
            tried_ids.add(src["id"])
            upstream_url = clean_base_url(src["base_url"]) + "/v1/chat/completions"
            headers = {"Authorization": f"Bearer {src['api_key']}", "Content-Type": "application/json"}
            async with httpx.AsyncClient(timeout=120.0) as client:
                r = await client.post(upstream_url, headers=headers, json=body)
            if r.status_code in (401, 403, 429):
                last_resp = r
                continue
            if r.status_code >= 400:
                return JSONResponse(status_code=r.status_code, content=r.json())
            data = r.json()
            break

        if not body.get("no_cache"):
            cache_put(req_model, messages, data)

        usage = data.get("usage") or {}
        raw_in = int(usage.get("prompt_tokens", 0))
        raw_out = int(usage.get("completion_tokens", 0))
        total = int(usage.get("total_tokens", 0))
        if raw_in == 0:
            raw_in = sum(estimate_tokens(m.get("content", "")) for m in messages)
        if raw_out == 0:
            if total > 0:
                raw_out = max(1, total - raw_in)
            else:
                raw_out = estimate_tokens(json.dumps(data.get("choices", ""), ensure_ascii=False))
        if raw_in + raw_out < total:
            raw_out = total - raw_in

        billed_tokens = int((raw_in * coeff) + (raw_out * coeff * OUTPUT_MULTIPLIER))

        with LOCK:
            cur = load_data()
            sk2 = find_subkey(cur, sk["key"])
            src2 = next((s for s in cur["sources"] if s["id"] == src["id"]), None)
            if sk2:
                sk2["used"] += billed_tokens
                register_key_success(cur, sk2)
                if subkey_remaining(sk2) <= 0: sk2["active"] = False
            if src2:
                src2["used_tokens"] += billed_tokens
            _log_request(cur, sk["key"], req_model, raw_in, raw_out, billed_tokens, "ok")
            save_data(cur)
            if src2:
                threading.Thread(target=notify_donor_low_balance, args=(src2,), daemon=True).start()

        return JSONResponse(content=data)

    async def event_gen():
        collected_in, collected_out = 0, 0
        completion_text = ""
        chunk_count = 0
        killed = False
        remaining0 = subkey_remaining(sk)
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("POST", upstream_url, headers=headers, json=body) as resp:
                    if resp.status_code >= 400:
                        yield f"data: {json.dumps({'error': 'Upstream error'})}\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    async for line in resp.aiter_lines():
                        if line.startswith("data: "):
                            payload = line[6:].strip()
                            if payload == "[DONE]":
                                yield "data: [DONE]\n\n"
                                break
                            try:
                                obj = json.loads(payload)
                                if obj.get("choices"):
                                    delta = obj["choices"][0].get("delta", {})
                                    if delta.get("content"):
                                        completion_text += delta["content"]
                                        chunk_count += 1
                                if obj.get("usage"):
                                    u = obj["usage"]
                                    collected_in = int(u.get("prompt_tokens", collected_in))
                                    collected_out = int(u.get("completion_tokens", collected_out))
                            except: pass
                            if chunk_count and chunk_count % 10 == 0:
                                billed_so_far = int((est_in * coeff) + (estimate_tokens(completion_text) * coeff * OUTPUT_MULTIPLIER))
                                if billed_so_far >= remaining0:
                                    killed = True
                                    break
                            yield line + "\n\n"
                        else:
                            if line.strip(): yield line + "\n\n"
            if killed:
                yield "data: [DONE]\n\n"
            if collected_in == 0:
                collected_in = max(10, est_in)
            if collected_out == 0:
                collected_out = max(1, len(completion_text) // 4)

            billed_tokens = int((collected_in * coeff) + (collected_out * coeff * OUTPUT_MULTIPLIER))
            if killed:
                billed_tokens = max(billed_tokens, remaining0)

            with LOCK:
                cur = load_data()
                sk2 = find_subkey(cur, sk["key"])
                src2 = next((s for s in cur["sources"] if s["id"] == src["id"]), None)
                if sk2:
                    sk2["used"] += billed_tokens
                    register_key_success(cur, sk2)
                    if subkey_remaining(sk2) <= 0: sk2["active"] = False
                if src2:
                    src2["used_tokens"] += billed_tokens
                _log_request(cur, sk["key"], req_model, collected_in, collected_out, billed_tokens, "killed" if killed else "ok")
                save_data(cur)
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")

# ---------- GRADIO UI LOGIC ----------
_GrSuccess = getattr(gr, "Success", gr.Info)

def _toast(fn):
    def wrapper(*args, **kwargs):
        result = fn(*args, **kwargs)
        results = list(result) if isinstance(result, (list, tuple)) else [result]
        for r in results:
            yield r
        text = str(results[0] or "").strip()
        if not text:
            return
        clean = text.replace("✅", "").replace("❌", "").replace("⚠️", "").strip()
        if "❌" in text or "недоступ" in text.lower() or "ошиб" in text.lower():
            raise gr.Error(clean)
        if "⚠️" in text:
            raise gr.Warning(clean)
        raise _GrSuccess(clean)
    return wrapper

def ui_db_status() -> str:
    if supabase is None:
        return ('<div style="display:inline-flex;align-items:center;gap:8px;padding:8px 14px;border-radius:12px;'
                'background:rgba(245,158,11,0.12);border:1px solid rgba(245,158,11,0.35);color:#FBBF24;'
                'font-size:14px;font-weight:600;">🟡 Статус БД: локальный файл keys_db.json '
                '(SUPABASE_URL / SUPABASE_KEY не заданы)</div>')
    try:
        supabase.table("gateway_data").select("data").eq("id", 1).limit(1).execute()
        return ('<div style="display:inline-flex;align-items:center;gap:8px;padding:8px 14px;border-radius:12px;'
                'background:rgba(16,185,129,0.12);border:1px solid rgba(16,185,129,0.35);color:#34D399;'
                'font-size:14px;font-weight:600;">🟢 Статус БД: Подключено (Supabase)</div>')
    except Exception as e:
        msg = _html.escape(f"{type(e).__name__}: {e}")[:220]
        return ('<div style="display:inline-flex;align-items:center;gap:8px;padding:8px 14px;border-radius:12px;'
                'background:rgba(239,68,68,0.12);border:1px solid rgba(239,68,68,0.4);color:#F87171;'
                'font-size:14px;font-weight:600;">🔴 Статус БД: Ошибка — ' + msg + '</div>')

@_toast
def ui_add_source(base_url: str, api_key: str, total_tokens: float, priority: float, allowed_models: str):
    if not base_url or not api_key: return "❌ Заполните все поля."
    err = validate_base_url(base_url)
    if err: return err
    d = load_data()
    for s in d["sources"]:
        if s["api_key"] == api_key.strip():
            return f"⚠️ Этот ключ уже добавлен в источник '{s['label']}'. Пожалуйста, вставьте новый."
    try:
        total = int(total_tokens)
        if total <= 0: raise ValueError
    except Exception: return "❌ Некорректный баланс."

    d["sources"].append({
        "id": uuid.uuid4().hex[:12], "label": base_url.split("//")[-1].split("/")[0],
        "base_url": clean_base_url(base_url), "api_key": api_key.strip(),
        "total_tokens": total, "used_tokens": 0,
        "priority": int(priority or 0),
        "allowed_models": (allowed_models or "").strip(),
        "created": datetime.now(timezone.utc).isoformat(),
    })
    save_data(d)
    return f"✅ Источник добавлен. Всего: {len(d['sources'])}."

def ui_sources_table():
    d = load_data()
    rows = []
    for i, s in enumerate(d["sources"], 1):
        total = max(int(s.get("total_tokens", 0)), 1)
        rem = max(int(source_remaining(s)), 0)
        used = max(total - rem, 0)
        pct = int(rem * 100 / total)
        bar = "█" * (pct // 10) + "░" * (10 - pct // 10)
        rows.append([i, s["label"], int(s.get("priority", 0)), (s.get("allowed_models") or "все") or "все",
                     f"{rem} / {total}", f"{used} ({100 - pct}%)", f"{bar} {pct}%"])
    return rows

def ui_donor_options():
    d = load_data()
    return [f"{i} · {s['label']} · остаток {max(int(source_remaining(s)), 0)}"
            for i, s in enumerate(d["sources"], 1)]

def ui_cut_donor_options():
    return ["♻️ Все доноры (балансировка)"] + ui_donor_options()

def ui_donor_number(option: str) -> float:
    try:
        return float(int(str(option).split("·")[0].strip()))
    except Exception:
        return 0.0

@_toast
def ui_cut(source_sel: str, percent: float, parts: float, model: str, univ_limit: float):
    d = load_data()
    try:
        idx, pct, cnt = int(ui_donor_number(source_sel)) - 1, float(percent), int(parts)
    except Exception: return "❌ Проверьте числа.", "", []
    if idx == -1:
        try:
            ulim = int(univ_limit)
        except Exception: return "❌ Проверьте числа.", "", []
        if ulim <= 0 or cnt <= 0 or cnt > 500:
            return "❌ Укажите лимит ключа (>0) и число ключей (1–500).", "", []
        pool_rem = sum(source_remaining(s) for s in d["sources"])
        if pool_rem < ulim * cnt:
            return f"❌ Суммарный остаток доноров ({pool_rem}) меньше, чем требуется ({ulim * cnt}).", "", []
        model_val = (model or "all").strip() or "all"
        created = []
        for _ in range(cnt):
            key = gen_key()
            d["subkeys"].append({
                "key": key, "source_id": None, "model": model_val,
                "limit": ulim, "used": 0, "created": datetime.now(timezone.utc).isoformat(), "active": True,
            })
            created.append([key, ulim, "🌐 " + model_val])
        save_data(d)
        stored = {k["key"] for k in load_data()["subkeys"]}
        missing = [c for c in created if c[0] not in stored]
        if missing:
            return f"⚠️ Создано {cnt} универсальных ключей, но {len(missing)} не найдено в базе — проверьте Supabase.", created, (created[-1][0] if created else "")
        return (f"✅ Создано {cnt} универсальных ключей 🌐 по {ulim} токенов — балансировщик сам выберет донора "
                f"при каждом запросе (сейчас в пуле {pool_rem} токенов)."), created, (created[-1][0] if created else "")
    if idx < 0 or idx >= len(d["sources"]): return "❌ Неверный номер.", "", []
    src = d["sources"][idx]
    rem = source_remaining(src)
    if rem <= 0: return "❌ Нет токенов.", "", []
    slice_total = int(rem * pct / 100.0)
    if slice_total < cnt: return "❌ Доля мала.", "", []
    per = slice_total // cnt
    if per <= 0: return "❌ Доля слишком мала для такого числа частей.", "", []
    src["allocated_tokens"] = int(src.get("allocated_tokens", 0)) + per * cnt
    model_val = (model or "all").strip() or "all"
    created = []
    for _ in range(cnt):
        key = gen_key()
        d["subkeys"].append({
            "key": key, "source_id": src["id"], "model": model_val,
            "limit": per, "used": 0, "created": datetime.now(timezone.utc).isoformat(), "active": True,
        })
        created.append([key, per, model_val])
    save_data(d)
    stored = {k["key"] for k in load_data()["subkeys"]}
    missing = [c for c in created if c[0] not in stored]
    if missing:
        return f"⚠️ Создано {cnt} ключей, но {len(missing)} из них не найдено в базе после сохранения — проверьте Supabase.", created, (created[-1][0] if created else "")
    return f"✅ Создано {cnt} ключей по {per} токенов (сохранение в БД проверено).", created, (created[-1][0] if created else "")

def ui_all_keys():
    d = load_data()
    rows = []
    for k in d["subkeys"]:
        rem = subkey_remaining(k)
        lim = int(k.get("limit", 0))
        status = "✅" if k.get("active", True) and rem > 0 else "⛔"
        status += "⛔" if subkey_blocked(k) > 0 else ""
        created = str(k.get("created", ""))[:16].replace("T", " ")
        ktype = "🌐" if not k.get("source_id") else "📦"
        rows.append([k["key"], k.get("model", "all"), f"{rem} / {lim}", status, ktype, created])
    return rows

@_toast
def ui_test_source(index: float) -> str:
    d = load_data()
    try:
        idx = int(index) - 1
    except Exception:
        return "❌ Некорректный номер."
    if idx < 0 or idx >= len(d["sources"]):
        return "❌ Нет такого донора."
    s = d["sources"][idx]
    url = clean_base_url(s["base_url"]) + "/v1/models"
    try:
        r = httpx.get(url, headers={"Authorization": f"Bearer {s['api_key']}"}, timeout=20.0)
        if r.status_code == 200:
            return f"✅ {s['label']}: 200 OK"
        return f"⚠️ {s['label']}: HTTP {r.status_code}"
    except Exception as e:
        return f"❌ {s['label']}: {e}"

@_toast
def ui_promo_gen(amount: float, parts: float):
    try:
        amt, cnt = int(amount), int(parts)
    except Exception:
        return "❌ Проверьте числа.", []
    if amt <= 0 or cnt <= 0 or cnt > 100:
        return "❌ Некорректный номинал или число кодов (1–100).", []
    d = load_data()
    promos = d.setdefault("promos", {})
    created = []
    for _ in range(cnt):
        code = "PROMO-" + secrets.token_hex(4).upper()
        promos[code] = {
            "amount": amt,
            "created": datetime.now(timezone.utc).isoformat(),
            "used_by": None,
        }
        created.append([code, amt, "—"])
    save_data(d)
    return f"✅ Создано {cnt} промокодов по {amt} токенов.", created

def ui_promos_table():
    d = load_data()
    return [[code, p["amount"], p.get("used_by") or "—", (p.get("created") or "")[:10]] for code, p in (d.get("promos") or {}).items()]

def ui_stats_24h():
    d = load_data()
    log = d.get("request_log") or []
    now = time.time()
    buckets: Dict[str, int] = {}
    for e in log:
        try:
            ts = datetime.fromisoformat(e["ts"]).timestamp()
        except Exception:
            continue
        if now - ts > 86400:
            continue
        hour = datetime.fromtimestamp(ts, timezone.utc).strftime("%H:00")
        buckets[hour] = buckets.get(hour, 0) + int(e.get("billed", 0))
    rows = [[h, buckets[h], round(buckets[h] / 1000.0 * PRICE_PER_1K, 2)] for h in sorted(buckets)]
    total = sum(buckets.values())
    rows.append(["ИТОГО за 24ч", total, round(total / 1000.0 * PRICE_PER_1K, 2)])
    return rows

def ui_request_log():
    d = load_data()
    log = (d.get("request_log") or [])[-50:]
    return [[e.get("ts", "")[:19].replace("T", " "), e.get("key", ""), e.get("model", ""), e.get("in", 0), e.get("out", 0), e.get("billed", 0), e.get("status", "")] for e in reversed(log)]

def ui_export_csv():
    d = load_data()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["key", "model", "limit", "used", "remaining", "active", "blocked_until", "created"])
    for k in d["subkeys"]:
        w.writerow([
            k["key"], k.get("model", "all"), k.get("limit", 0), k.get("used", 0),
            subkey_remaining(k), k.get("active", True),
            datetime.fromtimestamp(k["blocked_until"], timezone.utc).isoformat() if k.get("blocked_until") else "",
            k.get("created", ""),
        ])
    path = "/tmp/aikeys_clients.csv"
    with open(path, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())
    return path

# ---------- GRADIO BLOCKS ----------
def ui_block_key(key: str) -> str:
    token = (key or "").strip()
    d = load_data()
    sk = find_subkey(d, token)
    if not sk:
        return "❌ Ключ не найден."
    sk["active"] = False
    save_data(d)
    return f"⛔ Ключ {mask_key(sk['key'])} заблокирован."

def ui_unblock_key(key: str) -> str:
    token = (key or "").strip()
    d = load_data()
    sk = find_subkey(d, token)
    if not sk:
        return "❌ Ключ не найден."
    sk["active"] = True
    sk["blocked_until"] = 0
    sk["err_count"] = 0
    save_data(d)
    return f"✅ Ключ {mask_key(sk['key'])} разблокирован."

def ui_clear_cache() -> str:
    n = len(RESPONSE_CACHE)
    RESPONSE_CACHE.clear()
    return f"♻️ Кэш очищен ({n} записей)."

def ui_reset_stats() -> str:
    d = load_data()
    n = len(d.get("request_log") or [])
    d["request_log"] = []
    save_data(d)
    return f"🧹 Статистика сброшена (удалено {n} записей лога)."

def ui_logs_table(filt: str = "all"):
    d = load_data()
    log = (d.get("request_log") or [])[-100:]
    rows = []
    for e in reversed(log):
        st = str(e.get("status", ""))
        ok = st.startswith("2") or st == "cache"
        if filt == "ok" and not ok:
            continue
        if filt == "err" and ok:
            continue
        rows.append([e.get("ts", "")[:19].replace("T", " "), e.get("key", ""), e.get("model", ""),
                     e.get("in", 0), e.get("out", 0), e.get("billed", 0), st])
    return rows

def ui_export_logs_csv():
    d = load_data()
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["ts", "key", "model", "input", "output", "billed", "status"])
    for e in (d.get("request_log") or []):
        w.writerow([e.get("ts", ""), e.get("key", ""), e.get("model", ""),
                    e.get("in", 0), e.get("out", 0), e.get("billed", 0), e.get("status", "")])
    path = "/tmp/aikeys_logs.csv"
    with open(path, "w", encoding="utf-8") as f:
        f.write(buf.getvalue())
    return path

def ui_models_plot():
    d = load_data()
    log = d.get("request_log") or []
    counts = {}
    for e in log[-500:]:
        m = e.get("model") or "unknown"
        counts[m] = counts.get(m, 0) + 1
    try:
        import pandas as pd
        if not counts:
            return pd.DataFrame(columns=["model", "count"])
        return pd.DataFrame(sorted(counts.items(), key=lambda kv: -kv[1]), columns=["model", "count"])
    except Exception:
        return None

def ui_promo_redeem_admin(key: str, code: str) -> str:
    token = (key or "").strip()
    code = (code or "").strip().upper()
    d = load_data()
    sk = find_subkey(d, token)
    if not sk:
        return "❌ Ключ не найден."
    promo = (d.get("promos") or {}).get(code)
    if not promo:
        return "❌ Промокод не найден."
    if promo.get("used_by"):
        return f"❌ Промокод уже активирован ({promo.get('used_by')})."
    promo["used_by"] = mask_key(sk["key"])
    promo["used_at"] = datetime.now(timezone.utc).isoformat()
    sk["limit"] = int(sk["limit"]) + int(promo["amount"])
    if sk.get("active") is False and subkey_remaining(sk) > 0:
        sk["active"] = True
    save_data(d)
    return f"✅ Активирован +{promo['amount']} токенов. Остаток: {subkey_remaining(sk)}."

def ui_admin_info() -> str:
    pwd_set = bool(os.environ.get("ADMIN_PASSWORD"))
    if pwd_set:
        pwd = '🟢 Пароль админки: задан через переменную окружения <b>ADMIN_PASSWORD</b>. Смена: Settings → Variables and secrets → измените значение и перезапустите Space.'
    else:
        pwd = '🟡 Пароль админки: сгенерирован автоматически (смотрите лог запуска). Задайте переменную <b>ADMIN_PASSWORD</b> в Settings → Variables and secrets, чтобы закрепить свой.'
    return ('<div style="padding:10px 14px;border-radius:12px;background:rgba(255,255,255,.04);'
            'border:1px solid rgba(255,255,255,.1);font-size:13.5px;color:#CBD5E1;">' + pwd + '</div>')

def ui_refresh_donor_views():
    return ui_sources_table(), gr.update(choices=ui_cut_donor_options())


def ui_earnings():
    d = load_data()
    log = d.get("request_log") or []
    billed = sum(int(e.get("billed", 0)) for e in log)
    ok = sum(1 for e in log if str(e.get("status", "")).startswith("2"))
    revenue = billed / 1000.0 * PRICE_PER_1K
    return (
        "### 💰 Примерный доход: **" + f"{revenue:.2f}".replace(",", " ") + " ₽**\n\n"
        + "Списано токенов: **" + f"{billed}".replace(",", " ") + "** · "
        + "запросов в логе: **" + str(len(log)) + "** · "
        + "успешных (2xx): **" + str(ok) + "** · "
        + "тариф: **" + f"{PRICE_PER_1K:g}" + " ₽ / 1K токенов**"
    )


def ui_tokens_plot():
    rows = ui_stats_24h()
    data = [r for r in rows[:-1] if r and r[0] != "ИТОГО за 24ч"]
    try:
        import pandas as pd
        return pd.DataFrame(data, columns=["hour", "tokens", "revenue"])
    except Exception:
        return None


def ui_analytics():
    return ui_earnings(), ui_tokens_plot(), ui_models_plot(), ui_stats_24h()


ADMIN_CSS = """
footer { display: none !important; }
.gradio-container, body { background: #090B10 !important; color: #F8FAFC !important; }
/* ---------- вкладки ---------- */
.tab-nav { border-bottom: 1px solid rgba(255,255,255,.08) !important; gap: 4px !important; }
.tab-nav button {
    font-size: 14px !important; font-weight: 600 !important;
    color: #94A3B8 !important; background: transparent !important;
    border: none !important; border-radius: 10px 10px 0 0 !important;
    padding: 10px 16px !important;
}
.tab-nav button.selected {
    color: #F8FAFC !important;
    background: linear-gradient(135deg, rgba(124,58,237,.18), rgba(6,182,212,.12)) !important;
    box-shadow: inset 0 -2px 0 #7C3AED !important;
}
/* ---------- карточки ---------- */
.admin-card {
    background: rgba(255,255,255,.03) !important;
    border: 1px solid rgba(255,255,255,.1) !important;
    border-radius: 16px !important;
    padding: 14px !important;
    transition: border-color .25s ease, box-shadow .25s ease;
}
.admin-card:hover {
    border-color: rgba(124,58,237,.45) !important;
    box-shadow: 0 0 24px rgba(124,58,237,.12);
}
.admin-row { align-items: stretch !important; gap: 14px !important; }
/* ---------- поля ввода: стеклянные карточки ---------- */
input[type="text"], input[type="number"], input[type="password"], textarea {
    background: rgba(255,255,255,.03) !important;
    border: 1px solid rgba(255,255,255,.1) !important;
    border-radius: 12px !important;
    color: #F8FAFC !important;
}
input::placeholder, textarea::placeholder { color: #64748B !important; }
input:focus, textarea:focus {
    border-color: rgba(124,58,237,.65) !important;
    box-shadow: 0 0 0 2px rgba(124,58,237,.25) !important;
}
label span { color: #CBD5E1 !important; }
/* ---------- кнопки: градиент, без рамок ---------- */
.gr-button { border-radius: 12px !important; font-weight: 700 !important; }
.gr-button-primary {
    background: linear-gradient(135deg, #7C3AED 0%, #06B6D4 100%) !important;
    border: none !important; color: #FFFFFF !important;
    box-shadow: 0 4px 14px rgba(124,58,237,.35) !important;
    font-size: 15px !important; padding: 10px 18px !important;
    transition: box-shadow .2s ease, transform .2s ease;
}
.gr-button-primary:hover {
    box-shadow: 0 6px 22px rgba(6,182,212,.45) !important;
    transform: translateY(-1px);
}
.gr-button-secondary {
    background: rgba(255,255,255,.04) !important;
    border: 1px solid rgba(255,255,255,.12) !important;
    color: #E2E8F0 !important;
}
.gr-button-secondary:hover {
    border-color: rgba(124,58,237,.5) !important;
    background: rgba(124,58,237,.12) !important;
}
/* ---------- таблицы: тёмные, неоновые заголовки, зебра ---------- */
.gr-dataframe {
    background: #111827 !important;
    border: 1px solid rgba(255,255,255,.1) !important;
    border-radius: 12px !important;
}
.gr-dataframe table { background: transparent !important; }
.gr-dataframe thead th {
    background: rgba(124,58,237,.14) !important;
    color: #06B6D4 !important; font-weight: 700 !important;
    border-bottom: 1px solid rgba(255,255,255,.12) !important;
}
.gr-dataframe tbody tr:nth-child(even) { background: rgba(255,255,255,.03) !important; }
.gr-dataframe tbody td {
    color: #E2E8F0 !important; border: none !important;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px;
}
/* ---------- заголовки и аккордеоны ---------- */
.prose h1 {
    background: linear-gradient(90deg, #A78BFA, #67E8F9);
    -webkit-background-clip: text; background-clip: text;
    color: transparent !important;
}
.prose h2, .prose h3, .prose h4 { color: #F8FAFC !important; }
.gr-accordion, details {
    border: 1px solid rgba(255,255,255,.1) !important;
    border-radius: 12px !important;
    background: rgba(255,255,255,.02) !important;
}
.gr-block.gr-box { border-radius: 12px; }
/* ---------- адаптив: на телефоне всё в одну колонку ---------- */
@media (max-width: 900px) {
    .admin-row { flex-direction: column !important; }
    .admin-row > div { width: 100% !important; }
}
/* ---------- контейнер, курсор, футер ---------- */
.gradio-container { max-width: 1200px !important; margin: 0 auto !important; }
.gr-button { cursor: pointer !important; }
.gr-button:active { transform: scale(.97); }
.admin-footer {
    text-align: center; font-size: 12.5px; color: #64748B !important;
    padding: 14px 0 4px; border-top: 1px solid rgba(255,255,255,.06);
}
.admin-footer a { color: #67E8F9 !important; text-decoration: none; }
.tab-nav button { transition: color .2s ease, background .2s ease; }
"""


def _build_demo():
    theme = gr.themes.Base(
        primary_hue=gr.themes.colors.violet,
        secondary_hue=gr.themes.colors.cyan,
        neutral_hue=gr.themes.colors.slate,
        font=["Inter", "system-ui", "sans-serif"],
    ).set(
        body_background_fill="#090B10",
        body_background_fill_dark="#090B10",
        body_text_color="#F8FAFC",
        body_text_color_dark="#F8FAFC",
        block_background_fill="rgba(255,255,255,0.03)",
        block_background_fill_dark="rgba(255,255,255,0.03)",
        block_border_color="rgba(255,255,255,0.1)",
        block_border_width="1px",
        block_title_text_color="#CBD5E1",
        button_primary_background_fill="linear-gradient(135deg, #7C3AED 0%, #06B6D4 100%)",
        button_primary_background_fill_dark="linear-gradient(135deg, #7C3AED 0%, #06B6D4 100%)",
        button_primary_text_color="#FFFFFF",
        button_secondary_background_fill="rgba(255,255,255,0.04)",
        button_secondary_background_fill_dark="rgba(255,255,255,0.04)",
        button_secondary_text_color="#E2E8F0",
        input_background_fill="rgba(255,255,255,0.03)",
        input_background_fill_dark="rgba(255,255,255,0.03)",
        input_border_color="rgba(255,255,255,0.1)",
        input_border_width="1px",
    )
    model_choices = ["all"] + sorted(MODEL_COEFFICIENTS.keys())
    donor_opts = ["♻️ Все доноры (балансировка)"] + ui_donor_options()
    with gr.Blocks(title="AI Keys Gateway — Admin", theme=theme, css=ADMIN_CSS) as demo:
        gr.Markdown("# 🔐 AI Keys Gateway · Admin\n**Управление донорами, ключами и аналитикой шлюза.**")
        gr.HTML('<div style="display:inline-flex;align-items:center;gap:10px;padding:6px 14px;border-radius:999px;'
                'background:rgba(16,185,129,.1);border:1px solid rgba(16,185,129,.3);color:#34D399;'
                'font-size:13px;font-weight:600;">🟢 Сервер работает · v1.1.0 · '
                '<a href="https://github.com/licey37-nk/ai-keys-gateway" target="_blank" style="color:#67E8F9;">GitHub</a></div>')

        with gr.Tabs():
            with gr.Tab("⚙️ Ключи"):
                with gr.Row(elem_classes=["admin-row"]):
                    with gr.Column(elem_classes=["admin-card"]):
                        gr.Markdown("#### ✂️ Нарезать ключи")
                        cut_donor = gr.Dropdown(choices=donor_opts, value=(donor_opts[0] if donor_opts else None),
                                                allow_custom_value=False, label="Донор",
                                                info="♻️ — ключ без привязки: балансировщик сам выберет донора с наибольшим запасом")
                        with gr.Row():
                            cut_pct = gr.Number(label="Доля донора, %", value=50, precision=0,
                                                info="Только для привязки к конкретному донору")
                            cut_parts = gr.Number(label="Сколько ключей", value=5, precision=0)
                        univ_limit = gr.Number(label="Лимит одного ключа (для ♻️ универсальных)", value=100000,
                                               precision=0)
                        cut_model = gr.Dropdown(choices=model_choices, value="all", allow_custom_value=True,
                                                label="Модель", info="all — любая модель донора")
                        cut_btn = gr.Button("✂️ Нарезать ключи", variant="primary")
                        cut_msg = gr.Textbox(label="Статус", interactive=False)
                        last_key = gr.Textbox(label="🔑 Последний нарезанный ключ", type="password",
                                              interactive=False, show_copy_button=True, placeholder="—")
                        cut_out = gr.Dataframe(headers=["Ключ", "Лимит", "Модель"], interactive=False,
                                               show_copy_button=True)
                    with gr.Column(elem_classes=["admin-card"]):
                        gr.Markdown("#### ⚡ Быстрые действия")
                        gr.Markdown("Промокод крупным номиналом одним кликом — клиент активирует его в Личном кабинете.")
                        with gr.Row():
                            q1 = gr.Button("⚡ 1M", variant="primary")
                            q5 = gr.Button("⚡ 5M", variant="primary")
                            q25 = gr.Button("⚡ 25M", variant="primary")
                        quick_msg = gr.Textbox(label="Статус", interactive=False)
                        with gr.Accordion("🔒 Блокировка ключа", open=False):
                            lock_key = gr.Textbox(label="Ключ клиента", type="password",
                                                  placeholder="sk-aikeys-...", show_copy_button=True)
                            with gr.Row():
                                lock_btn = gr.Button("⛔ Заблокировать")
                                unlock_btn = gr.Button("🔓 Разблокировать")
                            lock_msg = gr.Textbox(label="Статус", interactive=False)
                        with gr.Accordion("🛠 Сервис и настройки", open=False):
                            admin_info = gr.HTML(value=ui_admin_info())
                            cache_btn = gr.Button("♻️ Очистить кэш ответов")
                            cache_msg = gr.Textbox(label="Статус", interactive=False)
                gr.Markdown("#### 🗂 Все ключи")
                with gr.Row():
                    keys_btn = gr.Button("🔄 Обновить данные")
                    keys_csv_btn = gr.Button("⬇ Скачать CSV", variant="primary")
                keys_table = gr.Dataframe(headers=["Ключ", "Модель", "Остаток / Лимит", "Статус", "Тип", "Создан"],
                                          interactive=False, show_copy_button=True)
                keys_csv_file = gr.File(label="Файл CSV", visible=False)

            with gr.Tab("👥 Доноры"):
                with gr.Row(elem_classes=["admin-row"]):
                    db_badge = gr.HTML(value=ui_db_status())
                    db_check = gr.Button("🔄 Проверить БД", scale=0)
                with gr.Row(elem_classes=["admin-row"]):
                    with gr.Column(elem_classes=["admin-card"]):
                        gr.Markdown("#### ➕ Добавить донора")
                        src_url = gr.Textbox(label="Base URL (host, /v1 или /v1/chat/completions)",
                                             placeholder="https://api.example.com/v1")
                        src_key = gr.Textbox(label="API-ключ донора", type="password", placeholder="sk-...")
                        with gr.Row():
                            src_total = gr.Number(label="Баланс донора, токенов", value=1000000, precision=0)
                            src_priority = gr.Number(label="Приоритет (выше = раньше)", value=0, precision=0)
                        src_models = gr.Textbox(label="Модели донора через запятую (пусто = все)",
                                                placeholder="gpt-4o, claude-3.5-sonnet")
                        src_add = gr.Button("➕ Добавить донора", variant="primary")
                        src_msg = gr.Textbox(label="Статус", interactive=False)
                    with gr.Column(elem_classes=["admin-card"]):
                        gr.Markdown("#### 🔍 Тест донора")
                        test_donor = gr.Dropdown(choices=donor_opts, value=(donor_opts[0] if donor_opts else None),
                                                 allow_custom_value=False, label="Донор")
                        test_btn = gr.Button("🔍 Проверить донора", variant="primary")
                        test_msg = gr.Textbox(label="Результат теста", interactive=False)
                        with gr.Accordion("🧪 ZeroGPU", open=False):
                            gpu_probe_btn = gr.Button("🧪 Проверить ZeroGPU", visible=True)
                            gpu_probe_msg = gr.Textbox(label="Результат", visible=True)
                            gpu_probe_btn.click(gpu_probe, inputs=None, outputs=gpu_probe_msg)
                gr.Markdown("#### 🗂 Доноры")
                with gr.Row():
                    src_refresh = gr.Button("🔄 Обновить доноров")
                src_table = gr.Dataframe(headers=["#", "Метка", "Приоритет", "Модели", "Остаток / Всего",
                                                  "Использовано", "Запас"],
                                         interactive=False)

            with gr.Tab("🎟 Промокоды"):
                with gr.Row(elem_classes=["admin-row"]):
                    with gr.Column(elem_classes=["admin-card"]):
                        gr.Markdown("#### 🎟 Сгенерировать промокоды")
                        gr.Markdown("Одноразовые коды. Клиент активирует их на сайте в Личном кабинете — "
                                    "токены добавляются к лимиту ключа.")
                        with gr.Row():
                            promo_amount = gr.Number(label="Номинал, токенов", value=100000, precision=0)
                            promo_parts = gr.Number(label="Сколько кодов", value=1, precision=0)
                        promo_btn = gr.Button("🎟 Сгенерировать промокоды", variant="primary")
                        promo_msg = gr.Textbox(label="Статус", interactive=False)
                        promos_btn = gr.Button("🔄 Обновить список")
                        promos_table = gr.Dataframe(headers=["Код", "Номинал", "Активирован", "Создан"],
                                                    interactive=False, show_copy_button=True)
                    with gr.Column(elem_classes=["admin-card"]):
                        gr.Markdown("#### ✅ Активировать промокод (тест)")
                        promo_key = gr.Textbox(label="Ключ клиента", type="password",
                                               placeholder="sk-aikeys-...", show_copy_button=True)
                        promo_code = gr.Textbox(label="Промокод", placeholder="PROMO-XXXXXXXX")
                        redeem_btn = gr.Button("✅ Активировать", variant="primary")
                        redeem_msg = gr.Textbox(label="Статус", interactive=False)

            with gr.Tab("📊 Аналитика"):
                earnings_md = gr.Markdown("Загружается…")
                plot = gr.LinePlot(value=None, x="hour", y="tokens",
                                   x_title="Час (UTC)", y_title="Токены",
                                   title="📈 Расход токенов за 24 часа", height=320)
                mplot = gr.BarPlot(value=None, x="model", y="count",
                                   x_title="Модель", y_title="Запросы",
                                   title="📊 Распределение запросов по моделям", height=320)
                stats_btn = gr.Button("🔄 Обновить аналитику", variant="primary")
                stats_table = gr.Dataframe(headers=["Час (UTC)", "Токены", "Доход, ₽"], interactive=False)

            with gr.Tab("🧾 Логи"):
                gr.Markdown("Последние 100 запросов через шлюз: ключ, модель, токены, статус.")
                with gr.Row():
                    log_filter = gr.Radio([("Все", "all"), ("Успешные", "ok"), ("Ошибки", "err")],
                                          value="all", label="Фильтр по статусу", scale=2)
                    log_btn = gr.Button("🔄 Обновить логи", scale=1)
                    log_csv_btn = gr.Button("⬇ Экспорт логов в CSV", variant="primary", scale=1)
                log_table = gr.Dataframe(headers=["Время (UTC)", "Ключ", "Модель", "Вход", "Выход", "Списано", "Статус"],
                                         interactive=False)
                log_csv_file = gr.File(label="Файл CSV", visible=False)
                with gr.Row():
                    reset_btn = gr.Button("🧹 Сбросить статистику")
                reset_msg = gr.Textbox(label="Статус", interactive=False)

        demo.load(ui_analytics, inputs=None, outputs=[earnings_md, plot, mplot, stats_table])
        demo.load(ui_db_status, inputs=None, outputs=[db_badge])
        demo.load(ui_all_keys, inputs=None, outputs=[keys_table])
        demo.load(ui_sources_table, inputs=None, outputs=[src_table])
        demo.load(ui_logs_table, inputs=None, outputs=[log_table])
        demo.load(ui_cut_donor_options, inputs=None, outputs=[cut_donor])
        db_check.click(ui_db_status, inputs=None, outputs=[db_badge])
        src_add.click(ui_add_source, inputs=[src_url, src_key, src_total, src_priority, src_models],
                      outputs=[src_msg]).then(ui_refresh_donor_views, inputs=None, outputs=[src_table, cut_donor])
        cut_btn.click(ui_cut, inputs=[cut_donor, cut_pct, cut_parts, cut_model, univ_limit],
                      outputs=[cut_msg, cut_out, last_key]).then(ui_all_keys, inputs=None, outputs=[keys_table])
        q1.click(lambda: ui_promo_gen(1000000, 1), inputs=None, outputs=[quick_msg, promos_table])
        q5.click(lambda: ui_promo_gen(5000000, 1), inputs=None, outputs=[quick_msg, promos_table])
        q25.click(lambda: ui_promo_gen(25000000, 1), inputs=None, outputs=[quick_msg, promos_table])
        lock_btn.click(ui_block_key, inputs=[lock_key], outputs=[lock_msg]).then(ui_all_keys, inputs=None, outputs=[keys_table])
        unlock_btn.click(ui_unblock_key, inputs=[lock_key], outputs=[lock_msg]).then(ui_all_keys, inputs=None, outputs=[keys_table])
        cache_btn.click(ui_clear_cache, inputs=None, outputs=[cache_msg])
        keys_btn.click(ui_all_keys, outputs=[keys_table])
        keys_csv_btn.click(ui_export_csv, inputs=None, outputs=[keys_csv_file])
        src_refresh.click(ui_sources_table, inputs=None, outputs=[src_table])
        test_btn.click(lambda sel: ui_test_source(ui_donor_number(sel)), inputs=[test_donor], outputs=[test_msg])
        promo_btn.click(ui_promo_gen, inputs=[promo_amount, promo_parts], outputs=[promo_msg, promos_table])
        promos_btn.click(ui_promos_table, outputs=[promos_table])
        redeem_btn.click(ui_promo_redeem_admin, inputs=[promo_key, promo_code],
                         outputs=[redeem_msg]).then(ui_promos_table, inputs=None, outputs=[promos_table])
        stats_btn.click(ui_analytics, inputs=None, outputs=[earnings_md, plot, mplot, stats_table])
        log_btn.click(ui_logs_table, inputs=[log_filter], outputs=[log_table])
        log_filter.change(ui_logs_table, inputs=[log_filter], outputs=[log_table])
        log_csv_btn.click(ui_export_logs_csv, inputs=None, outputs=[log_csv_file])
        reset_btn.click(ui_reset_stats, inputs=None, outputs=[reset_msg]).then(ui_analytics, inputs=None, outputs=[earnings_md, plot, mplot, stats_table])
        gr.HTML('<div class="admin-footer">🔐 AI Keys Gateway Admin · v1.1.0 · '
                '<a href="https://github.com/licey37-nk/ai-keys-gateway" target="_blank">GitHub</a> '
                '· Gradio 5.49.1 · Supabase</div>')
        return demo

try:
    demo = _build_demo()
except Exception:
    import traceback as _tb
    UI_BUILD_ERROR = _tb.format_exc()
    print(f"[INIT] Gradio UI build failed, API will run without admin UI:\n{UI_BUILD_ERROR}")
    demo = None

if demo is None:
    # Минимальный fallback-UI: без него ZeroGPU-сканер HF не находит ни одной
    # @spaces.GPU-функции, привязанной к событию, и убивает контейнер
    # (RUNTIME_ERROR "No @spaces.GPU function detected").
    try:
        with gr.Blocks(title="AI Keys Gateway — API") as demo:
            gr.Markdown("## 🔐 AI Keys Gateway\n\nАдмин-панель временно недоступна (ошибка сборки UI), API работает.")
            gpu_btn = gr.Button("🧪 Проверить ZeroGPU")
            gpu_out = gr.Textbox(label="Результат")
            gpu_btn.click(gpu_probe, inputs=None, outputs=gpu_out)
        print("[INIT] Fallback UI with gpu_probe wired")
    except Exception:
        import traceback as _tb2
        print(f"[INIT] Fallback UI build failed too:\n{_tb2.format_exc()}")
        demo = None

# Зеркало API под префиксом /gradio_api: SSR-фронт раннера HF проксирует к
# Python только пути /gradio_api/*, остальные отдаёт как SPA-заглушку.
# Клонируем чистые APIRoute (include_router обернул бы их в _IncludedRouter,
# который перехватывает /gradio_api/* и затирает служебные роуты gradio).
from fastapi.routing import APIRoute as _APIRoute

_gateway_routes = [r for r in api.router.routes if isinstance(r, _APIRoute)]
_gateway_routes += [
    _APIRoute(
        "/gradio_api" + r.path,
        endpoint=r.endpoint,
        methods=sorted(r.methods or []),
        name=r.name,
        include_in_schema=False,
    )
    for r in list(_gateway_routes)
]

if demo is not None:
    demo.queue(default_concurrency_limit=4)
    app = gr.mount_gradio_app(api, demo, path="/")
else:
    app = api

# demo.launch() создаёт собственное внутреннее FastAPI-приложение без наших
# API-роутов. Внедряем их в обслуживающее приложение через обёртку над
# App.create_app (тем же приёмом пользуется сам пакет spaces).
from gradio.routes import App as _GradioApp

def _inject_gateway_routes(target):
    if target is None:
        return False
    try:
        router = getattr(target, "router", None)
        if router is None:
            print("[INIT] API route injection skipped: target has no router")
            return False
        paths = [getattr(r, "path", None) for r in router.routes]
        if "/api/stats" in paths:
            print("[INIT] Gateway API routes already present")
            return True
        router.routes[0:0] = list(_gateway_routes)
        print(f"[INIT] Injected {len(_gateway_routes)} gateway API routes into the serving app")
        return True
    except Exception as e:
        print(f"[INIT] API route injection failed: {e}")
        return False

_original_create_app = _GradioApp.create_app

def _create_app_with_gateway_api(*args, **kwargs):
    app = _original_create_app(*args, **kwargs)
    _inject_gateway_routes(app)
    return app

_GradioApp.create_app = _create_app_with_gateway_api

# Запуск в штатном режиме HF: gradio сам разруливает схему Node-прокси/портов
# из переменных окружения раннера. Явные server_name/server_port/ssr_mode здесь
# ломают связку: Python начинает спорить за 7860 с фронтовым прокси раннера.
if __name__ == "__main__":
    if demo is not None:
        demo.launch(show_error=True)
    else:
        import uvicorn
        uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))
