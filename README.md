# SHL Assessment Recommender

A conversational FastAPI agent that guides hiring managers from vague intent to a grounded shortlist of SHL Individual Test Solutions.

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
playwright install chromium --with-deps   # only needed for scraping
```

### 2. Set your API key

```bash
export ANTHROPIC_API_KEY=sk-ant-...
```

### 3. (Recommended) Scrape the live SHL catalog

```bash
python scraper.py             # ~2 min, saves data/catalog.json
python scraper.py --details   # also visits each product page for richer descriptions
```

If you skip this step, the service uses the bundled fallback catalog (`data/catalog_fallback.json`) which contains ~40 known Individual Test Solutions.

### 4. Build the vector index

```bash
python build_index.py
```

### 5. Run the service

```bash
uvicorn main:app --host 0.0.0.0 --port 8000
```

---

## API

### `GET /health`

Returns `{"status": "ok"}` with HTTP 200.

### `POST /chat`

**Request:**
```json
{
  "messages": [
    {"role": "user", "content": "Hiring a Java developer who works with stakeholders"},
    {"role": "assistant", "content": "Sure. What is the seniority level?"},
    {"role": "user", "content": "Mid-level, around 4 years"}
  ]
}
```

**Response:**
```json
{
  "reply": "Got it. Here are 5 assessments that fit a mid-level Java developer who collaborates with stakeholders.",
  "recommendations": [
    {"name": "Java 8 (New)", "url": "https://www.shl.com/...", "test_type": "K"},
    {"name": "OPQ32r",       "url": "https://www.shl.com/...", "test_type": "P"}
  ],
  "end_of_conversation": false
}
```

Constraints:
- `recommendations` is `[]` while clarifying, comparing, or refusing.
- `recommendations` has 1–10 items when committing to a shortlist.
- `end_of_conversation` is `true` only when the task is complete.
- Maximum 8 messages per request (evaluator cap).

---

## Deployment

### Render (recommended — free tier)

1. Push this repo to GitHub.
2. Create a new Web Service on [render.com](https://render.com), point it at your repo.
3. Render detects `render.yaml` automatically.
4. Add `ANTHROPIC_API_KEY` as an environment variable in the Render dashboard.
5. Deploy — the `/health` endpoint allows up to 2 minutes for cold start.

### Fly.io

```bash
fly launch --name shl-recommender
fly secrets set ANTHROPIC_API_KEY=sk-ant-...
fly deploy
```

### Railway / Modal / Hugging Face Spaces

All work with the Dockerfile. Set `ANTHROPIC_API_KEY` as a secret.

---

## Evaluation

Run the local eval harness:

```bash
python eval.py          # traces + behavior probes
python eval.py --probe  # behavior probes only
```

---

## Architecture

```
POST /chat
    │
    ├─ Pydantic validation (schema, turn cap)
    │
    ├─ Retrieval
    │    └─ Build query from last 3 user turns
    │    └─ Sentence-transformer encode → FAISS ANN search → top-15 candidates
    │
    ├─ LLM call (claude-sonnet-4-20250514)
    │    └─ System prompt: role + catalog summary + 15 retrieved candidates
    │    └─ Conversation history as messages
    │    └─ JSON-only output format
    │
    └─ Validation
         └─ Parse JSON → strip hallucinated URLs → clamp to 10 → return
```

### Key design decisions

| Decision | Rationale |
|---|---|
| **Retrieve then generate** | Grounds the LLM in real catalog data; prevents hallucinated product names/URLs |
| **Single LLM call per request** | Keeps latency well under the 30s timeout |
| **Stateless API** | No DB required; full conversation history per request as specified |
| **Sentence-transformers + FAISS** | No external API needed for retrieval; fast cold-start; runs on free-tier CPU |
| **URL validation post-LLM** | Belt-and-suspenders: even if the model invents a URL it gets stripped |
| **Fallback catalog** | Service works immediately without a successful scrape |
| **`all-MiniLM-L6-v2`** | 384-dim, 22M params, runs in ~50ms on CPU, strong on short passages |

### Test-type codes

| Code | Meaning |
|---|---|
| A | Ability & Aptitude |
| B | Biodata / Situational Judgement |
| C | Competencies |
| D | Development & 360 |
| E | Assessment Exercises |
| K | Knowledge & Technical Skills |
| M | Motivation |
| P | Personality & Behavior |
| S | Simulations |
