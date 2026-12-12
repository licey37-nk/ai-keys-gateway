# 🔐 AI Keys Gateway

**Единая точка входа к AI-моделям. Enterprise-прокси. OpenAI-совместимый API.**

Один API-ключ (`sk-aikeys-...`) — полный доступ к Claude, Gemini, GPT-4o, DeepSeek и другим моделям через собственный шлюз на базе FastAPI.

## ✨ Возможности

- **OpenAI-совместимый API** — `/v1/chat/completions` и `/v1/models`, работает с любым клиентом (OpenAI SDK, LangChain, curl)
- **Стриминг** — поддержка `stream: true` (SSE)
- **Нарезка подключей** — распределение лимитов токенов между пользователями
- **Round-Robin балансировка** между несколькими upstream-источниками
- **Учёт токенов** — точный расход по каждому ключу и источнику
- **Личный кабинет** — проверка баланса и истории запросов на сайте
- **Keep-alive** — GitHub Actions пингует шлюз каждые 14 минут, чтобы Space не засыпал

## 🌐 Ссылки

| Ресурс | Адрес |
|---|---|
| Сайт (личный кабинет) | https://licey37-nk.github.io/ai-keys-gateway/ |
| API-шлюз | https://radis-76-my-api-gateway.hf.space |
| OpenAI Base URL | `https://radis-76-my-api-gateway.hf.space/v1` |
| Сообщество ВК | https://vk.ru/club244159671 |

## 🚀 Быстрый старт

```python
from openai import OpenAI

client = OpenAI(
    api_key="sk-aikeys-...",  # ваш ключ
    base_url="https://radis-76-my-api-gateway.hf.space/v1",
)

response = client.chat.completions.create(
    model="gpt-4o",
    messages=[{"role": "user", "content": "Привет!"}],
)
print(response.choices[0].message.content)
```

## 📁 Структура

```
├── index.html              # Лендинг + личный кабинет (GitHub Pages)
├── app.py                  # Бэкенд: FastAPI + Gradio (Hugging Face Space)
├── requirements.txt        # Зависимости бэкенда
└── .github/workflows/
    └── ping.yml            # Keep-alive пинг каждые 14 минут
```

## 🛠 Технологии

`FastAPI` · `Gradio` · `httpx` · `Tailwind CSS` · `GitHub Pages` · `GitHub Actions` · `Hugging Face Spaces`
