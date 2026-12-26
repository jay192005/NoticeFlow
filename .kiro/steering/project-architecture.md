# Project Architecture — NoticeFlow

## End-to-End Data Flow

```text
WhatsApp
  -> whatsapp-bot/src/index.js
     -> prefilter.js (group and noise filtering)
     -> uploader.js (media limits, deduplication, HTTP)
  -> backend/app/main.py (FastAPI API)
     -> backend/app/services/router.py
        -> classifier.py (FastEmbed + Logistic Regression)
        -> extractor.py (RapidOCR, PDF, Office, and text extraction)
     -> backend/app/models.py and database.py
  -> MySQL (schema in db/init.sql)
  -> frontend/ (React + TypeScript dashboard)
```

The production inference path is CPU-only. `ml/text_message_model/` contains training data and scripts; its runtime artifact is stored in `backend/app/ml_artifacts/`. `ml/layoutmv3/` is a separate legacy experiment and is not loaded by the production router.

## Important Paths

| Path | Role |
|---|---|
| `backend/app/main.py` | FastAPI routes, startup initialization, OCR warm-up, and SLA scheduler |
| `backend/app/auth.py` | Password hashing and JWT helpers |
| `backend/app/database.py` | Async SQLAlchemy engine and session dependency |
| `backend/app/models.py` | SQLAlchemy table mappings |
| `backend/app/schemas.py` | API request and response models |
| `backend/app/services/classifier.py` | Semantic classification and routing confidence |
| `backend/app/services/router.py` | Content-type routing and text fusion |
| `backend/app/services/extractor.py` | OCR and document text extraction |
| `backend/app/services/sla_sweeper.py` | Review-queue SLA auto-publishing |
| `backend/app/ml_artifacts/semantic_notice_clf.pkl` | Production classifier artifact |
| `db/init.sql` | Complete fresh-install schema |
| `db/migrations/001_sla_alter.sql` | SLA upgrade for existing databases |
| `whatsapp-bot/src/index.js` | WhatsApp client and message handlers |
| `whatsapp-bot/src/prefilter.js` | Message filtering and group allowlist |
| `whatsapp-bot/src/uploader.js` | Backend transport and media firewall |
| `whatsapp-bot/mediaDecryptor.js` | WhatsApp encrypted-media decryption |
| `frontend/src/App.tsx` | Dashboard interface |
| `frontend/src/api/client.ts` | Typed frontend API client |

## Deployment

Docker Compose builds the backend from `backend/`, the bot from `whatsapp-bot/`, and the frontend from `frontend/`. MySQL receives `db/init.sql` during first initialization. Set the required database and authentication secrets in `.env`; keep group allowlisting restrictive in production.

For local development, start the backend with `uvicorn app.main:app --app-dir backend`, run the bot from `whatsapp-bot/`, and run the Vite dashboard from `frontend/`.
