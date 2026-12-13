---
title: AI Keys Gateway
emoji: 🔐
colorFrom: purple
colorTo: blue
sdk: gradio
sdk_version: 5.49.1
app_file: app.py
pinned: false
---

# AI Keys Gateway — Hugging Face Space

OpenAI-совместимый шлюз к AI-моделям (FastAPI + Gradio-админка).

Этот файл — конфигурация Space: поле `sdk_version` задаёт версию gradio
в образе раннера HF. Файл автоматически заливается в Space как `README.md`
workflow-ом `sync-space.yml` из репозитория `licey37-nk/ai-keys-gateway`,
поэтому вручную на HF его редактировать не нужно.
