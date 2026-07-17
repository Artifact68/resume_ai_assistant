# Resume RAG Advisor

Resume RAG Advisor — локальный программный прототип рекомендательной системы для улучшения резюме. Система принимает текст резюме, опционально текст вакансии и пользовательский контекст, ищет релевантные фрагменты в корпусе вакансий через RAG-подход, рассчитывает `match_score` и возвращает структурированные рекомендации.

## Архитектура

- **FastAPI backend** (`app/api`) — валидирует запросы, запускает анализ, retrieval, scoring и генерацию ответа.
- **Streamlit frontend** (`frontend/streamlit_app.py`) — предоставляет демонстрационный интерфейс для ввода резюме и вакансии.
- **Preprocessing** (`app/utils`, `app/rag/document_builder.py`) — очищает HTML, нормализует текст, разбирает CSV и формирует документы вакансий.
- **Chunking** (`app/rag/chunking.py`) — делит документы вакансий на поисковые фрагменты.
- **Embeddings + Qdrant** (`app/rag/embeddings.py`, `app/rag/qdrant_client.py`) — строит векторы и сохраняет их в Qdrant; для тестов есть in-memory fallback.
- **Analysis and scoring** (`app/services`) — извлекает навыки из явно обозначенных секций, анализирует резюме/вакансию и рассчитывает соответствие.
- **Generation** (`app/services/generator.py`) — совместим с Qwen2.5 через `transformers`, но по умолчанию использует детерминированный fallback, чтобы MVP запускался без загрузки тяжёлой модели.

## Требования

- Python 3.11+
- Docker / Docker Compose для Qdrant
- CSV-файл вакансий в формате UTF-8 с разделителем `;`

## Формат входных данных

Навыки извлекаются детерминированно только из обязательных секций. Qwen не используется для поиска навыков.

### Резюме

```text
Навыки:
Python
FastAPI
PostgreSQL
Git

Soft skills:
Ответственность
Командная работа
Готовность учиться
```

### Вакансия

```text
Требования:
Python
FastAPI
PostgreSQL
Docker

Soft skills:
Ответственность
Внимательность
Умение задавать вопросы
```

Поддерживаются Markdown-заголовки, маркированные списки и перечисления через запятую или точку с запятой. Для наиболее предсказуемого результата рекомендуется указывать один навык на строку.

## Установка

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Запуск Qdrant

```bash
docker compose up -d qdrant
```

Qdrant будет доступен на `http://localhost:6333`.

## Индексация CSV

Положите датасет в `data/raw/vacancies.csv`, затем выполните:

```bash
python scripts/build_vacancy_index.py --csv-path data/raw/vacancies.csv --limit 5000 --batch-size 64
```

Скрипт читает CSV, очищает описание вакансии, формирует нормализованный документ, разбивает его на чанки, строит эмбеддинги и загружает данные в коллекцию `vacancies`. Загрузка в Qdrant выполняется батчами (`--batch-size`, по умолчанию `64`), чтобы не превышать HTTP-лимит размера JSON payload.

## Запуск backend

```bash
uvicorn app.api.main:app --reload --host 0.0.0.0 --port 8000
```

Проверка состояния:

```bash
curl http://localhost:8000/health
```

## Запуск frontend

```bash
streamlit run frontend/streamlit_app.py
```

По умолчанию frontend обращается к `http://localhost:8000`. При необходимости задайте другой адрес:

```bash
API_URL=http://localhost:8001 streamlit run frontend/streamlit_app.py
```

## Пример запроса к `/analyze`

```bash
curl -X POST http://localhost:8000/analyze \
  -H 'Content-Type: application/json' \
  -d '{
    "resume_text": "Навыки:\nPython\nSQL\npandas\nExcel\n\nSoft skills:\nАналитическое мышление\nВнимательность",
    "vacancy_text": "Требования:\nPython\nSQL\nPower BI\nA/B testing\n\nSoft skills:\nАналитическое мышление",
    "user_context": "Хочу устроиться на junior data analyst",
    "top_k": 5,
    "max_new_tokens": 700,
    "temperature": 0.3
  }'
```

## Пример результата

```json
{
  "match_score": 45,
  "summary": "Резюме частично соответствует вакансии; стоит доработать пробелы: Power BI, A/B testing.",
  "strengths": ["В резюме уже отражён навык: Python"],
  "weaknesses": ["Не раскрыт или отсутствует важный навык: Power BI"],
  "matched_skills": ["Python", "SQL"],
  "missing_skills": ["Power BI", "A/B testing"],
  "recommendations": {"about": ["Укажите целевую роль и 2–3 ключевые технологии."]},
  "rewritten_about": "Начинающий специалист...",
  "used_context": [],
  "warnings": []
}
```

## Структура проекта

```text
app/api/                 FastAPI endpoints and schemas
app/core/                settings and logging
app/services/            resume/vacancy analysis, scoring, prompt and generation
app/rag/                 chunking, document building, embeddings and Qdrant access
app/utils/               text cleaning and CSV parsing helpers
frontend/                Streamlit UI
scripts/                 indexing and dataset utility scripts
data/examples/           sample resume and vacancy text
tests/                   unit and API tests
```

## Ограничения MVP

- Поддерживается только текстовый ввод резюме, без PDF/DOCX.
- Для извлечения навыков обязательны секции `Навыки:` / `Требования:` и `Soft skills:`.
- `match_score` объединяет совпадение hard skills, soft skills и embedding-based semantic score.
- Генерация Qwen2.5 отключена по умолчанию, чтобы прототип запускался локально без большой модели; включите `LOAD_LOCAL_LLM=true` в `.env`.
- Качество рекомендаций зависит от качества входного текста и построенного RAG-индекса.
- Система не гарантирует трудоустройство и не заменяет полноценную HR-экспертизу.

## Возможные направления развития

- Загрузка PDF/DOCX и извлечение текста.
- Reranker поверх Qdrant results.
- История анализов и пользовательские профили.
- Экспорт рекомендаций в PDF/DOCX.
- Серверный deploy и авторизация.
