# CASE//INTEL

### Uncertainty-Aware Investigation & Candidate Matching

CASE//INTEL is a FastAPI-based investigation support system designed to help officers search case records, compare evidence, and rank potential matches.

> **CASE//INTEL ranks and explains. It never asserts an identification.**

The system uses a seven-stage matching pipeline combining structured attributes, semantic evidence, and local facial comparison. Final decisions remain with the authorized officer.

---

## Features

* Uncertainty-aware case records
* Indexed hard filtering for fast candidate reduction
* Temporal projection of age and height
* Semantic comparison of identification marks
* Local ArcFace-based facial comparison
* Image-quality-aware facial scoring
* Confidence ranking with evidence-coverage adjustment
* Adaptive evidence questions for ambiguous results
* Officer verification and rejection workflows
* Gemini integration for text extraction and semantic processing
* Local fallbacks when optional AI services are unavailable
* SQLite by default
* PostgreSQL support
* REST API with interactive Swagger documentation
* Officer authentication and decision auditing
* Analytics and geographic case summaries

---

## System Architecture

The matching pipeline consists of seven stages:

| Stage                        | Description                                                                                    |
| ---------------------------- | ---------------------------------------------------------------------------------------------- |
| **01 — Data Ingestion**      | Normalises the probe and resolves exact, range, and unknown values                             |
| **02 — Hard Search**         | Reduces candidates using indexed attributes such as sex, blood type, time range, and geography |
| **03 — Attribute Filtering** | Compares uncertain attributes using interval semantics and temporal projection                 |
| **04 — Semantic Comparison** | Compares identification-mark descriptions using embeddings                                     |
| **05 — Facial Comparison**   | Compares local ArcFace embeddings using cosine similarity                                      |
| **06 — Quality Adjustment**  | Adjusts facial evidence according to image quality                                             |
| **07 — Confidence Ranking**  | Fuses available evidence and adjusts confidence according to evidence coverage                 |

The result also describes the **shape of the candidate distribution**:

* **Concentrated** — one or more candidates clearly separate from the rest.
* **Distributed** — several candidates have similar scores, indicating that additional evidence may be required.

A high ranking is therefore treated as a **lead, not an identification**.

---

## Uncertainty-Aware Matching

CASE//INTEL distinguishes between:

* **Exact values**
* **Ranges**
* **Unknown values**

Unknown information is treated as **missing evidence**, not negative evidence.

For example, if a candidate has no recorded blood type, that missing value does not automatically count against them.

Scores use the following interpretation:

|  Score | Meaning                         |
| -----: | ------------------------------- |
|   `+1` | Strong agreement                |
|    `0` | Neutral / insufficient evidence |
|   `-1` | Evidence against                |
| `None` | Information unavailable         |

Evidence coverage is tracked separately so that a candidate with very little information cannot appear highly confident simply because they happened to match one attribute.

---

## Temporal Evidence

Some attributes change over time.

For example, a child's recorded age and height are projected forward before comparison with a later observation.

This prevents historical measurements from being treated as if they were static attributes.

Temporal projection is deliberately conservative:

* projected ranges are widened to account for individual variation;
* evidence weight decreases as the projection period increases;
* long-term projections cannot become decisive evidence on their own.

---

## Facial Comparison

Facial processing runs **entirely locally**.

No photograph is sent to Gemini or another cloud API for face detection, embedding, or comparison.

The local pipeline is:

```text
Image
  ↓
Face Detection
  ↓
Quality Assessment
  ↓
5-Point Alignment
  ↓
ArcFace Embedding
  ↓
L2 Normalisation
  ↓
Cosine Similarity
```

The production backend uses the InsightFace `buffalo_l` model pack, which provides face detection and ArcFace-based embeddings.

The API exposes similarity and quality information, but **never serialises or returns facial embeddings**.

### Face API

```python
client.check_quality(image)
client.get_embedding(image)
client.cosine_similarity(a, b)
client.compare_faces(image_a, image_b)
```

A comparison contains information such as:

```json
{
  "similarity": 0.86,
  "reference_quality": 0.92,
  "candidate_quality": 0.71,
  "usable": true
}
```

### Quality-Aware Evidence

Facial similarity is adjusted according to image quality.

A poor-quality image therefore cannot contribute the same amount of evidence as a high-quality image, even when its raw cosine similarity is high.

The system also accounts for the measured reliability of the currently loaded facial backend.

---

## NLP & Gemini

Gemini is used for **language and semantic processing**, not face identification.

It can assist with:

* structured extraction from free-text identification marks;
* text embeddings;
* semantic comparison;
* evidence narratives;
* soft-attribute extraction.

The NLP layer is provider-agnostic through `NlpClient`:

```python
client.extract_features(text)
client.generate_embedding(text)
client.semantic_similarity(a, b)
```

Model output is validated using Pydantic schemas before reaching the matching pipeline.

If Gemini is unavailable because of a missing key, timeout, quota issue, API error, or invalid response, the system falls back to deterministic/local processing.

---

## Model Backends

Optional model backends can be installed separately.

### Default

The system works without external AI services using local fallback implementations.

### Optional

* **InsightFace / ArcFace** — local facial comparison
* **Gemini** — text extraction, embeddings, narratives and semantic processing
* **Sentence Transformers** — optional local semantic embeddings

The backend health endpoint reports which implementations are currently active.

---

# Getting Started

## Requirements

* Python **3.11+**
* SQLite, or PostgreSQL if desired
* Optional:

  * Gemini API key
  * InsightFace model dependencies

> Python 3.11 or 3.12 is recommended for the broadest compatibility with machine-learning dependencies.

---

## 1. Create a Virtual Environment

### Windows

```powershell
cd backend

python -m venv .venv
.venv\Scripts\activate

pip install -r requirements.txt
```

### Linux / macOS

```bash
cd backend

python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

---

## 2. Seed the Database

The bundled dataset contains fictional records for development and demonstrations.

```bash
python -m app.seed --records 1500 --reset
```

All seeded data is fictional.

---

## 3. Start the API

```bash
uvicorn app.main:app --reload
```

The API will be available at:

```text
http://localhost:8000
```

Interactive API documentation:

```text
http://localhost:8000/docs
```

Start with:

```text
GET /api/health
```

This endpoint reports the current database and model backend status.

---

# PostgreSQL

SQLite is used by default and requires no additional setup.

To use PostgreSQL:

```bash
pip install "psycopg[binary]"
```

Create your environment file:

```bash
cp .env.example .env
```

Then configure:

```env
CASEINTEL_DATABASE_URL=postgresql://user:password@localhost:5432/caseintel
```

Check the connection before starting the application:

```bash
python scripts/check_db.py
```

Then seed the database:

```bash
python -m app.seed --records 1500 --reset
```

Never commit `.env` or database credentials to source control.

---

# Optional AI Models

Install the optional model dependencies:

```bash
pip install -r requirements-models.txt
```

For training/test dependencies:

```bash
pip install -r requirements-train.txt --index-url https://download.pytorch.org/whl/cpu
```

Configure Gemini:

```env
CASEINTEL_GEMINI_API_KEY=your_key_here
```

Then verify the API key:

```bash
python scripts/check_gemini.py
```

The verification script performs a real API call and distinguishes between common failures such as:

* missing key;
* invalid key;
* unavailable model;
* quota failure;
* successful connection.

The API key itself is never printed.

---

# Model Configuration

Model names can be configured through environment variables:

```env
CASEINTEL_GEMINI_MODEL=gemini-3.6-flash
CASEINTEL_GEMINI_EMBED_MODEL=gemini-embedding-001
CASEINTEL_GEMINI_PIN_MODELS=true
```

When model pinning is disabled, the service can select a compatible alternative if the configured model is unavailable.

For demonstrations, model pinning is recommended so that the backend configuration remains deterministic.

After changing the embedding model, existing stored vectors should be regenerated:

```bash
python scripts/reembed_marks.py --dry-run
python scripts/reembed_marks.py
```

Vectors generated by different embedding models are never compared directly.

---

# API

| Method | Endpoint                    | Description                         |
| ------ | --------------------------- | ----------------------------------- |
| `POST` | `/api/cases`                | Create a case                       |
| `GET`  | `/api/cases`                | Search and filter cases             |
| `GET`  | `/api/cases/{id}`           | Retrieve a case                     |
| `POST` | `/api/cases/{id}/marks`     | Add an identification mark          |
| `POST` | `/api/cases/{id}/images`    | Upload and process an image         |
| `POST` | `/api/marks/extract`        | Extract structured marks from text  |
| `POST` | `/api/cases/{id}/match`     | Run the matching pipeline           |
| `POST` | `/api/matches/{run}/answer` | Submit an officer answer            |
| `POST` | `/api/cases/{id}/verify`    | Verify, reject, or request evidence |
| `GET`  | `/api/health`               | Backend and system health           |
| `GET`  | `/api/analytics/*`          | Analytics and summaries             |

Full interactive documentation is available at:

```text
http://localhost:8000/docs
```

---

# Officer Authentication

Officer accounts can be created using:

```bash
python scripts/create_officer.py \
  --badge KA-INSP-4471 \
  --name "A. Raghunathan" \
  --rank "Insp." \
  --station "Bengaluru City" \
  --state Karnataka
```

List accounts:

```bash
python scripts/create_officer.py --list
```

Authentication uses:

* scrypt password hashing;
* per-user salts;
* HMAC-signed session tokens;
* token expiry;
* role information;
* login auditing.

For deployments requiring authentication:

```env
CASEINTEL_AUTH_SECRET=your_secret
CASEINTEL_AUTH_REQUIRED=true
```

The development bootstrap account should be replaced with proper accounts before deployment.

---

# Docker

Build and start the stack:

```bash
docker compose up --build
```

Seed the database:

```bash
docker compose exec api python -m app.seed --records 1500 --reset
```

---

# Testing

Install the test dependencies:

```bash
pip install -r requirements-train.txt
```

Run the complete test suite:

```bash
python -m pytest -q
```

The test suite covers:

* uncertainty and interval semantics;
* unknown-value neutrality;
* evidence fusion;
* coverage shrinkage;
* temporal projection;
* attribute weight decay;
* facial quality adjustment;
* ArcFace loss;
* semantic comparison;
* side conflicts;
* adaptive questions;
* API workflows.

---

# Project Structure

```text
backend/
├── app/
│   ├── config.py
│   ├── schemas.py
│   ├── db/
│   │   └── models.py
│   ├── core/
│   │   ├── uncertainty.py
│   │   ├── temporal.py
│   │   ├── geo.py
│   │   ├── semantic.py
│   │   ├── arcface.py
│   │   ├── quality.py
│   │   ├── fusion.py
│   │   ├── hard_search.py
│   │   ├── names.py
│   │   ├── adaptive.py
│   │   └── pipeline.py
│   └── services/
│       ├── vision.py
│       ├── face.py
│       ├── gemini.py
│       ├── nlp.py
│       └── nlp_schemas.py
│
├── scripts/
│   ├── check_db.py
│   ├── check_gemini.py
│   ├── compare_faces.py
│   ├── create_officer.py
│   ├── reembed_marks.py
│   └── calibrate_face.py
│
├── requirements.txt
├── requirements-models.txt
├── requirements-train.txt
└── .env.example
```

---

# Data & Privacy

All bundled case records and portraits are **fictional** and intended only for development and demonstration.

The system is designed so that:

* facial processing happens locally;
* facial embeddings are stored internally but never returned through the API;
* Gemini is not used for facial identification;
* unknown values are not treated as negative evidence;
* automated rankings do not constitute identification decisions.

---

# Limitations & Production Considerations

CASE//INTEL is a **demonstration and research system**, not a production police-records platform.

Before deployment with real case data, additional controls would be required, including:

* jurisdiction-level authorisation;
* stronger identity and access management;
* login rate limiting;
* multi-factor authentication;
* token revocation;
* device/session management;
* encryption of sensitive data and embeddings at rest;
* secure object storage for media;
* signed media URLs;
* formal retention and deletion policies;
* audit and access monitoring;
* legal/privacy review;
* compliance review under applicable Indian data-protection requirements.

The current authentication layer should therefore **not be considered sufficient for live sensitive case data**.

---

# Design Principle

CASE//INTEL is built around one principle:

> **Evidence should inform an investigation, not silently become an identification.**

The system produces candidates, scores, explanations, uncertainty, and evidence gaps. The final decision remains with the authorized human officer.
