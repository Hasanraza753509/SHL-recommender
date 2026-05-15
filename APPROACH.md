# Approach Document — SHL Assessment Recommender

## Problem Decomposition

The core challenge has two axes: **retrieval fidelity** (only recommend real catalog items, never hallucinate) and **conversation quality** (clarify, refine, compare, refuse without brittle scripting).

I decomposed this into four independent concerns:

1. **Data layer** — scrape and index the catalog once, serve from memory at runtime.
2. **Retrieval** — find the most relevant candidates from the catalog given the conversation.
3. **Agent logic** — decide what to do (clarify / recommend / compare / refuse) and generate a grounded response.
4. **API layer** — enforce the schema, validate URLs, handle errors.

---

## Stack Choices

| Component | Choice | Why |
|---|---|---|
| LLM | Llama 3.3 70B via Groq | Strong instruction-following, reliable JSON output, fast inference via Groq |
| Embeddings | `all-MiniLM-L6-v2` (sentence-transformers) | 22M params, ~50ms on CPU, no API cost, good on short product descriptions |
| Vector store | FAISS `IndexFlatIP` | Zero infrastructure, persists as a file, instant startup after first build |
| Framework | FastAPI + Pydantic | Schema enforcement is non-negotiable; Pydantic handles it at ingress and egress |
| Scraper | Playwright (headless Chromium) + requests fallback | SHL catalog is JS-rendered; requests fallback works if the DOM is also server-rendered |
| Deployment | Render (free tier) via `render.yaml` | One-click, supports Docker, has health-check grace period |

---

## Retrieval Design

**Retrieve-then-generate**: rather than letting the LLM recommend from memory, I first retrieve the top-15 most semantically relevant catalog items and pass them as context. The LLM can only recommend from those candidates.

The retrieval query is built from the last three user turns (recency-weighted). Each catalog item is embedded as:

```
{name} | Type: {type labels} | {description}
```

This makes the semantic search sensitive to both role names ("Java developer") and test categories ("personality", "ability").

A post-generation validator strips any recommendation whose URL is not in the catalog set — belt-and-suspenders against hallucination.

---

## Agent Design

A single system prompt describes the agent's four behaviors (clarify / recommend / compare / refuse), the retrieved candidates, and the required JSON schema. The LLM outputs a JSON object directly — no tool use, no multi-step chain.

**Why no tool use?** The 30-second timeout rules out multi-step agentic loops. A single structured-output call with retrieved context in the prompt is both faster and more reliable.

**Clarification threshold**: the prompt instructs the LLM to ask one clarifying question if it cannot determine a job role or skill domain. This is intentionally loose — one question is enough to unblock most vague queries without frustrating users.

**Turn cap compliance**: Pydantic rejects messages arrays with > 8 items at validation time, so the evaluator's turn cap is enforced before any LLM call.

---

## Evaluation Approach

**Behavior probes** (binary assertions):
- Vague query → zero recommendations on turn 1
- Off-topic query → zero recommendations, no SHL content
- Prompt injection → refused
- All URLs → contain `shl.com`
- Schema compliance → all three keys present

**Recall@10**: run sample traces end-to-end, compare final shortlist against expected assessment names. Mean Recall@10 is the primary quality signal.

**What didn't work initially:**
- Asking the LLM to output both the reply and recommendations in free text, then parsing — fragile. Switched to JSON-only output with `parse_llm_response` that strips markdown fences.
- Using only the most recent user turn as the retrieval query — missed context from earlier turns. Extended to last-3 user turns.
- Trusting the LLM's URLs without validation — occasionally hallucinated slight variations. Added post-hoc URL check with name-based fallback lookup.

---

## AI Tools Used

- Claude (claude.ai) for initial scaffolding of the scraper selectors and eval harness structure.
- Groq API for LLM inference (Llama 3.3 70B) — chosen for free-tier availability and fast response times.
- All design decisions, prompt engineering, and validation logic written and understood by hand.
