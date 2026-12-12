import os
import json
import uuid
import secrets
import hashlib
import threading
from typing import Optional, List, Dict, Any
from datetime import datetime
from collections import defaultdict

import httpx
import spaces
import gradio as gr
from fastapi import FastAPI, Request, HTTPException, Header
from fastapi.responses import StreamingResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

# ---------- CONFIG ----------
DB_FILE = "keys_db.json"
LOCK = threading.RLock()
ROUND_ROBIN_COUNTER = defaultdict(int)

BASE_URL_PUBLIC = os.environ.get("SPACE_HOST", "localhost")
if not BASE_URL_PUBLIC.startswith("http"):
    BASE_URL_PUBLIC = f"https://{BASE_URL_PUBLIC}"

# ---------- STORAGE (SUPABASE + LOCAL FALLBACK) ----------
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").strip().rstrip("/")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "").strip()
SUPABASE_TABLE = "gateway_data"
_supabase_client = None

def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()

def _default_data() -> Dict[str, Any]:
    return {
        "sources": [],
        "subkeys": [],
        "admin_password_hash": hash_password("admin12345"),
    }

def _get_supabase():
    global _supabase_client
    if _supabase_client is None:
        if not SUPABASE_URL or not SUPABASE_KEY:
            raise RuntimeError("SUPABASE_URL / SUPABASE_KEY are not configured")
        from supabase import create_client
        _supabase_client = create_client(SUPABASE_URL, SUPABASE_KEY)
    return _supabase_client

def _supabase_load() -> Optional[Dict[str, Any]]:
    client = _get_supabase()
    resp = client.table(SUPABASE_TABLE).select("data").eq("id", 1).limit(1).execute()
    rows = resp.data or []
    if not rows:
        return None
    return rows[0].get("data")

def _supabase_save(d: Dict[str, Any]) -> None:
    client = _get_supabase()
    client.table(SUPABASE_TABLE).upsert({"id": 1, "data": d}).execute()

def _save_local(d: Dict[str, Any]) -> None:
    tmp = DB_FILE + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=2)
    os.replace(tmp, DB_FILE)

def _load_local() -> Dict[str, Any]:
    if not os.path.exists(DB_FILE):
        d = _default_data()
        _save_local(d)
        return d
    try:
        with open(DB_FILE, "r", encoding="utf-8") as f:
            d = json.load(f)
        base = _default_data()
        base.update(d)
        return base
    except Exception:
        d = _default_data()
        _save_local(d)
        return d

def load_data() -> Dict[str, Any]:
    with LOCK:
        if SUPABASE_URL and SUPABASE_KEY:
            try:
                remote = _supabase_load()
                if remote:
                    base = _default_data()
                    base.update(remote)
                    _save_local(base)
                    return base
                # Таблица пуста — переносим локальные данные (если есть) в Supabase
                d = _load_local()
                try:
                    _supabase_save(d)
                except Exception as e:
                    print("[supabase] init save failed:", e)
                return d
            except Exception as e:
                print("[supabase] load failed, using local file:", e)
        return _load_local()

def save_data(d: Dict[str, Any]) -> None:
    with LOCK:
        _save_local(d)
        if SUPABASE_URL and SUPABASE_KEY:
            try:
                _supabase_save(d)
            except Exception as e:
                print("[supabase] save failed, local copy kept:", e)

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

def source_remaining(s: Dict[str, Any]) -> int:
    return max(0, int(s["total_tokens"]) - int(s["used_tokens"]))

def estimate_tokens(messages: List[Dict[str, Any]]) -> int:
    total = 0
    for m in messages or []:
        c = m.get("content", "")
        if isinstance(c, list):
            c = " ".join([p.get("text", "") for p in c if isinstance(p, dict)])
        total += max(1, len(str(c)) // 4) + 4
    return total

def clean_base_url(url: str) -> str:
    url = url.strip().rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3].rstrip("/")
    return url

def pick_source_round_robin(d: Dict[str, Any], model: str) -> Optional[Dict[str, Any]]:
    candidates = [s for s in d["sources"] if source_remaining(s) > 0]
    if not candidates:
        return None
    idx = ROUND_ROBIN_COUNTER[model] % len(candidates)
    ROUND_ROBIN_COUNTER[model] += 1
    return candidates[idx]

# ---------- FASTAPI APP ----------
api = FastAPI(title="AI Keys Gateway")
api.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

def _auth_key(authorization: Optional[str]) -> str:
    if not authorization:
        raise HTTPException(status_code=401, detail="Missing Authorization header")
    parts = authorization.split()
    if len(parts) == 2 and parts[0].lower() == "bearer":
        return parts[1].strip()
    return authorization.strip()

# Эндпоинт для проверки баланса с фронтенда
@api.get("/api/check")
async def api_check(key: str = "", authorization: Optional[str] = Header(None)):
    d = load_data()
    token = key or _auth_key(authorization)
    sk = find_subkey(d, token)
    if not sk:
        raise HTTPException(status_code=401, detail="Invalid API key")
    rem = subkey_remaining(sk)
    if rem <= 0:
        raise HTTPException(status_code=429, detail="Token limit exceeded")
    return {
        "status": "ok",
        "remaining": rem,
        "limit": int(sk["limit"]),
        "used": int(sk["used"]),
        "model": sk.get("model", "all"),
        "active": sk.get("active", True),
        "created": sk.get("created", "")
    }

# Эндпоинт для живой статистики на сайте
@api.get("/api/stats")
async def api_stats():
    d = load_data()
    total_keys = len(d["subkeys"])
    active_keys = sum(1 for k in d["subkeys"] if k.get("active", True) and subkey_remaining(k) > 0)
    total_used = sum(int(k["used"]) for k in d["subkeys"])
    sources_count = len(d["sources"])
    return {
        "total_keys": total_keys,
        "active_keys": active_keys,
        "total_tokens_processed": total_used,
        "sources_count": sources_count
    }

@api.get("/v1/models")
async def list_models(authorization: Optional[str] = Header(None)):
    d = load_data()
    key = _auth_key(authorization)
    sk = find_subkey(d, key)
    if not sk or not sk.get("active", True):
        raise HTTPException(status_code=401, detail="Invalid API key")
    if subkey_remaining(sk) <= 0:
        raise HTTPException(status_code=429, detail="Token limit exceeded")
    model = sk.get("model") or "all"
    if model == "all":
        data = [
            {"id": "gpt-3.5-turbo", "object": "model", "owned_by": "gateway"},
            {"id": "gpt-4o-mini", "object": "model", "owned_by": "gateway"},
            {"id": "gpt-4o", "object": "model", "owned_by": "gateway"},
            {"id": "qwen-coder", "object": "model", "owned_by": "gateway"},
        ]
    else:
        data = [{"id": model, "object": "model", "owned_by": "gateway"}]
    return {"object": "list", "data": data}

@api.post("/v1/chat/completions")
async def chat_completions(request: Request, authorization: Optional[str] = Header(None)):
    d = load_data()
    key = _auth_key(authorization)
    sk = find_subkey(d, key)
    if not sk or not sk.get("active", True):
        raise HTTPException(status_code=401, detail="Invalid API key")
    if subkey_remaining(sk) <= 0:
        raise HTTPException(status_code=429, detail="Token limit exceeded")

    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid JSON body")

    req_model = body.get("model", "gpt-3.5-turbo")
    allowed = sk.get("model") or "all"
    if allowed != "all" and req_model != allowed:
        raise HTTPException(status_code=403, detail=f"Model '{req_model}' not allowed. Allowed: {allowed}")

    stream = bool(body.get("stream", False))
    messages = body.get("messages", [])
    prompt_tokens = estimate_tokens(messages)

    src = pick_source_round_robin(d, req_model)
    if not src:
        raise HTTPException(status_code=503, detail="No available upstream source")

    upstream_url = clean_base_url(src["base_url"]) + "/v1/chat/completions"
    headers = {"Authorization": f"Bearer {src['api_key']}", "Content-Type": "application/json"}

    if not stream:
        try:
            async with httpx.AsyncClient(timeout=120.0) as client:
                r = await client.post(upstream_url, headers=headers, json=body)
            if r.status_code >= 400:
                return JSONResponse(status_code=r.status_code, content=r.json())
            data = r.json()
        except Exception as e:
            raise HTTPException(status_code=502, detail=f"Upstream error: {e}")

        usage = data.get("usage") or {}
        total_used = int(usage.get("total_tokens") or (prompt_tokens + 10))
        _consume(d, sk, src, total_used)
        return JSONResponse(content=data)

    async def event_gen():
        collected = 0
        completion_text = ""
        try:
            async with httpx.AsyncClient(timeout=None) as client:
                async with client.stream("POST", upstream_url, headers=headers, json=body) as resp:
                    if resp.status_code >= 400:
                        text = await resp.aread()
                        yield f"data: {json.dumps({'error': text.decode('utf-8', 'ignore')})}\n\n"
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
                                delta = obj.get("choices", [{}])[0].get("delta", {})
                                if "content" in delta and delta["content"]:
                                    completion_text += delta["content"]
                                if obj.get("usage"):
                                    collected = int(obj["usage"].get("total_tokens", collected))
                            except Exception:
                                pass
                            yield line + "\n\n"
                        else:
                            if line.strip():
                                yield line + "\n\n"
            if collected == 0:
                collected = prompt_tokens + max(1, len(completion_text) // 4)
            _consume(d, sk, src, collected)
        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")

def _consume(d: Dict[str, Any], sk: Dict[str, Any], src: Dict[str, Any], tokens: int) -> None:
    tokens = max(1, int(tokens))
    with LOCK:
        cur = load_data()
        sk2 = find_subkey(cur, sk["key"])
        src2 = next((s for s in cur["sources"] if s["id"] == src["id"]), None)
        if sk2:
            sk2["used"] = int(sk2["used"]) + tokens
            if subkey_remaining(sk2) <= 0:
                sk2["active"] = False
        if src2:
            src2["used_tokens"] = int(src2["used_tokens"]) + tokens
        save_data(cur)

# ---------- CUSTOM CSS ----------
CUSTOM_CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');
body, .gradio-container { background-color: #090B10 !important; font-family: 'Inter', sans-serif !important; color: #E2E8F0 !important; }
.glass-panel { background: rgba(20, 25, 38, 0.7) !important; backdrop-filter: blur(16px) !important; border: 1px solid rgba(255, 255, 255, 0.08) !important; border-radius: 16px !important; padding: 24px !important; margin-bottom: 20px !important; }
.btn-primary { background: linear-gradient(135deg, #7C3AED 0%, #06B6D4 100%) !important; border: none !important; color: white !important; border-radius: 8px !important; }
.gr-input, .gr-box { background: rgba(0, 0, 0, 0.2) !important; border: 1px solid rgba(255, 255, 255, 0.1) !important; border-radius: 8px !important; color: #fff !important; }
.mono-text { font-family: 'JetBrains Mono', monospace !important; }
footer { display: none !important; }
"""

@spaces.GPU
def gpu_check():
    return "✅ ZeroGPU активен"

# ---------- GRADIO UI LOGIC ----------
def ui_balance(api_key: str):
    if not api_key or not api_key.strip(): return "❌ Введите API-ключ.", "", "", ""
    d = load_data()
    sk = find_subkey(d, api_key.strip())
    if not sk: return "❌ Ключ не найден.", "", "", ""
    status = "✅ Активен" if sk.get("active", True) and subkey_remaining(sk) > 0 else "⛔ Исчерпан"
    rem = subkey_remaining(sk)
    limit = int(sk['limit'])
    percent = (rem / limit) * 100 if limit > 0 else 0
    bar = f"<div style='width: 100%; background: rgba(255,255,255,0.1); border-radius: 8px; overflow: hidden; height: 20px;'><div style='width: {percent}%; background: linear-gradient(90deg, #7C3AED, #06B6D4); height: 100%;'></div></div>"
    info = f"Остаток: {rem:,} / {limit:,} токенов.{bar}".replace(",", " ")
    return status, info, f"Модель: {sk.get('model', 'all')}", f"Base URL: {BASE_URL_PUBLIC}/v1"

def ui_add_source(label: str, base_url: str, api_key: str, total_tokens: float):
    if not base_url or not api_key: return "❌ Заполните все поля."
    try:
        total = int(total_tokens)
        if total <= 0: raise ValueError
    except Exception: return "❌ Некорректный баланс."
    d = load_data()
    d["sources"].append({
        "id": uuid.uuid4().hex[:12], "label": label or "Без метки",
        "base_url": clean_base_url(base_url), "api_key": api_key.strip(),
        "total_tokens": total, "used_tokens": 0, "created": datetime.utcnow().isoformat(),
    })
    save_data(d)
    return f"✅ Источник '{label}' добавлен. Всего: {len(d['sources'])}."

def ui_sources_table():
    d = load_data()
    return [[i, s["label"], clean_base_url(s["base_url"]), f"{source_remaining(s)} / {s['total_tokens']}"] for i, s in enumerate(d["sources"], 1)]

def ui_cut(source_index: float, percent: float, parts: float, model: str):
    d = load_data()
    try:
        idx, pct, cnt = int(source_index) - 1, float(percent), int(parts)
    except Exception: return "❌ Проверьте числа.", []
    if idx < 0 or idx >= len(d["sources"]): return "❌ Неверный номер.", []
    if pct <= 0 or pct > 100: return "❌ Доля 1..100%.", []
    if cnt <= 0: return "❌ Частей > 0.", []
    src = d["sources"][idx]
    rem = source_remaining(src)
    if rem <= 0: return "❌ Нет токенов.", []
    slice_total = int(rem * pct / 100.0)
    if slice_total < cnt: return "❌ Доля мала.", []
    per = slice_total // cnt
    model_val = (model or "all").strip() or "all"
    created = []
    for _ in range(cnt):
        key = gen_key()
        d["subkeys"].append({
            "key": key, "source_id": src["id"], "model": model_val,
            "limit": per, "used": 0, "created": datetime.utcnow().isoformat(), "active": True,
        })
        created.append([key, per, model_val])
    save_data(d)
    return f"✅ Создано {cnt} ключей по {per} токенов.", created

def ui_change_password(old: str, new: str):
    d = load_data()
    if hash_password(old) != d["admin_password_hash"]: return "❌ Старый неверен."
    if not new or len(new) < 6: return "❌ Короткий пароль."
    d["admin_password_hash"] = hash_password(new)
    save_data(d)
    return "✅ Пароль обновлён."

def ui_all_keys():
    d = load_data()
    return [[k["key"], k.get("model", "all"), f"{subkey_remaining(k)} / {k['limit']}", "✅" if k.get("active", True) and subkey_remaining(k) > 0 else "⛔", k.get("created", "")[:10]] for k in d["subkeys"]]

# ---------- GRADIO BLOCKS ----------
with gr.Blocks(title="AI Keys Gateway") as demo:
    gr.HTML("""<div style="text-align: center; margin-bottom: 2rem;"><h1 style="font-size: 2.5rem; font-weight: 700; background: linear-gradient(to right, #7C3AED, #06B6D4); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0.5rem;">AI Keys Gateway</h1><p style="color: #94A3B8; font-size: 1.1rem; max-width: 600px; margin: 0 auto;">Enterprise-уровень проксирования. Нарезка долями. Балансировка. Real-Time стриминг.</p></div>""")

    with gr.Tabs():
        with gr.Tab("👤 Проверка баланса"):
            with gr.Column(elem_classes="glass-panel"):
                bal_key = gr.Textbox(label="Ваш API-ключ", placeholder="sk-aikeys-...", type="password", elem_classes="mono-text")
                bal_btn = gr.Button("Проверить баланс", variant="primary", elem_classes="btn-primary")
                with gr.Row():
                    bal_status = gr.Textbox(label="Статус", interactive=False)
                    bal_model = gr.Textbox(label="Модель", interactive=False)
                bal_rem = gr.HTML(label="Прогресс")
                bal_url = gr.Textbox(label="Base URL", interactive=False, elem_classes="mono-text")
                bal_rem_hidden = gr.Textbox(visible=False) 
                bal_btn.click(ui_balance, inputs=[bal_key], outputs=[bal_status, bal_rem_hidden, bal_model, bal_url]).then(lambda x: f"<div style='color:#94A3B8; font-size:0.9rem;'>{x}</div>", inputs=[bal_rem_hidden], outputs=[bal_rem])

        with gr.Tab("⚙️ Админка"):
            with gr.Column(elem_classes="glass-panel", visible=True) as login_panel:
                gr.Markdown("### 🔒 Вход в панель управления")
                with gr.Row():
                    adm_pwd = gr.Textbox(label="Пароль", type="password", value="")
                    adm_login_btn = gr.Button("Войти", variant="primary", elem_classes="btn-primary")
                adm_msg = gr.Textbox(label="Статус", interactive=False)
                
            with gr.Column(visible=False) as admin_panel:
                with gr.Row():
                    gr.Markdown("### 👑 Панель управления")
                    adm_logout_btn = gr.Button("Выйти / Заблокировать", variant="secondary", scale=0)

                with gr.Column(elem_classes="glass-panel"):
                    gr.Markdown("#### Блок 1. Источники (доноры)")
                    with gr.Row():
                        src_label = gr.Textbox(label="Метка", placeholder="Например, TAXAI2")
                        src_url = gr.Textbox(label="Base URL", placeholder="https://api.example.com", elem_classes="mono-text")
                        src_key = gr.Textbox(label="API-ключ", type="password", elem_classes="mono-text")
                        src_total = gr.Number(label="Токенов", value=1000000, precision=0)
                    src_add = gr.Button("➕ Добавить источник", variant="primary", elem_classes="btn-primary")
                    src_msg = gr.Textbox(label="Результат", interactive=False)
                    src_table = gr.Dataframe(headers=["#", "Метка", "Base URL", "Остаток / Всего"], interactive=False)
                    src_refresh = gr.Button("🔄 Обновить", variant="secondary")

                with gr.Column(elem_classes="glass-panel"):
                    gr.Markdown("#### Блок 2. Нарезка долями")
                    with gr.Row():
                        cut_idx = gr.Number(label="Номер источника", value=1, precision=0)
                        cut_pct = gr.Number(label="Доля, %", value=33.3)
                        cut_parts = gr.Number(label="Частей", value=3, precision=0)
                        cut_model = gr.Textbox(label="Модель (all или название)", value="all")
                    cut_btn = gr.Button("✂️ Нарезать", variant="primary", elem_classes="btn-primary")
                    cut_msg = gr.Textbox(label="Результат", interactive=False)
                    cut_out = gr.Dataframe(headers=["Ключ", "Лимит", "Модель"], interactive=False, elem_classes="mono-text")

                with gr.Column(elem_classes="glass-panel"):
                    gr.Markdown("#### Все выпущенные ключи")
                    keys_btn = gr.Button("🔄 Показать", variant="secondary")
                    keys_table = gr.Dataframe(headers=["Ключ", "Модель", "Остаток / Лимит", "Активен", "Создан"], interactive=False, elem_classes="mono-text")

                with gr.Column(elem_classes="glass-panel"):
                    gr.Markdown("#### Смена пароля")
                    with gr.Row():
                        pwd_old = gr.Textbox(label="Старый", type="password")
                        pwd_new = gr.Textbox(label="Новый", type="password")
                    pwd_btn = gr.Button("💾 Сменить", variant="primary", elem_classes="btn-primary")
                    pwd_msg = gr.Textbox(label="Результат", interactive=False)

            def do_login(pwd):
                d = load_data()
                if pwd and hash_password(pwd) == d["admin_password_hash"]:
                    return gr.update(visible=False), gr.update(visible=True), "✅ Доступ разрешён"
                return gr.update(visible=True), gr.update(visible=False), "❌ Неверный пароль"

            adm_login_btn.click(do_login, inputs=[adm_pwd], outputs=[login_panel, admin_panel, adm_msg])
            adm_logout_btn.click(lambda: (gr.update(visible=True), gr.update(visible=False), "", ""), inputs=None, outputs=[login_panel, admin_panel, adm_pwd, adm_msg])

            src_add.click(ui_add_source, inputs=[src_label, src_url, src_key, src_total], outputs=[src_msg])
            src_refresh.click(ui_sources_table, outputs=[src_table])
            cut_btn.click(ui_cut, inputs=[cut_idx, cut_pct, cut_parts, cut_model], outputs=[cut_msg, cut_out])
            keys_btn.click(ui_all_keys, outputs=[keys_table])
            pwd_btn.click(ui_change_password, inputs=[pwd_old, pwd_new], outputs=[pwd_msg])

    with gr.Row():
        _probe_btn = gr.Button("⚡ GPU Status", variant="secondary")
        _probe_out = gr.Textbox(label="Статус GPU", interactive=False)
        _probe_btn.click(gpu_check, inputs=None, outputs=_probe_out)

app = gr.mount_gradio_app(api, demo, path="/")

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=4).launch(server_name="0.0.0.0", server_port=7860, css=CUSTOM_CSS, show_error=True)
