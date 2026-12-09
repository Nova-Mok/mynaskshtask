# MyNaksh: Personalized AI Chat

A small FastAPI chat service that answers with an LLM (Google Gemini), keeps a short window of
conversation history per session, saves useful facts about the user as long-term memory,
and retrieves only the facts relevant to each new question.

- **Stack:** Python 3.11+, FastAPI, SQLite, Google Gemini (`google-genai` SDK); swappable for a mock LLM
- **Tests:** 41 automated tests, all offline (no API key needed); lint/format with ruff

---

## 1. Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env          # then set GEMINI_API_KEY (or LLM_PROVIDER=mock)
uvicorn app.main:create_app --factory --reload
```

Open http://localhost:8000/docs for interactive Swagger docs, or run the example scenario:

```bash
./scripts/demo.sh             # in a second terminal
```

If port 8000 is already in use (e.g. by Docker), start with `--port 8001` and run
`./scripts/demo.sh http://localhost:8001`.

**No API key?** Run with the deterministic mock LLM. Memory, history and retrieval all still
work; only the reply text is canned:

```bash
LLM_PROVIDER=mock uvicorn app.main:create_app --factory
```

**Run the tests and lint:**

```bash
pytest -q
ruff check . && ruff format --check .
```

### Configuration (env vars or `.env`)

| Variable | Default | Meaning |
|---|---|---|
| `LLM_PROVIDER` | `gemini` | `gemini` or `mock` |
| `GEMINI_API_KEY` | (none) | Google AI Studio API key |
| `LLM_MODEL` | `gemini-3.5-flash` | Gemini model ID |
| `LLM_THINKING_LEVEL` | `low` | Gemini thinking level; `low` keeps chat replies fast |
| `MEMORY_EXTRACTOR` | `rules` | `rules` or `llm` (see §3) |
| `MEMORY_TOP_K` | `5` | Max memories given to the LLM per turn |
| `HISTORY_MAX_MESSAGES` | `6` | Recent messages (≈3 turns) sent to the LLM |
| `DATABASE_PATH` | `data/mynaksh.db` | SQLite file |

---

## 2. Architecture

```
app/
├── main.py                 # app factory + dependency wiring (composition root)
├── config.py               # pydantic-settings
├── models.py               # internal dataclasses: ChatMessage, Memory, MemoryCandidate…
├── api/
│   ├── routes.py           # POST /chat, GET memories, GET history, /health
│   └── schemas.py          # HTTP request/response models
├── services/
│   ├── chat_service.py     # orchestrates one chat turn
│   └── prompt_builder.py   # system prompt + message list
├── memory/
│   ├── topics.py           # shared keyword lexicon (career, relationship, finance…)
│   ├── extractors.py       # what to remember: rules, or LLM with rules fallback
│   └── retriever.py        # what to recall: topic + keyword scoring
├── llm/
│   ├── base.py             # LLMClient protocol + LLMError
│   ├── gemini_client.py    # Gemini implementation
│   ├── mock.py             # deterministic test double that records its calls
│   └── factory.py
└── storage/
    ├── database.py         # SQLite schema + connection handling
    └── repositories.py     # HistoryRepository, MemoryRepository
```

### One chat turn (`ChatService.chat`)

```
POST /chat
  │
  ├─1─ HistoryRepository.recent(user, session, N)          short-term context
  ├─2─ MemoryExtractor.extract(message) → MemoryRepository.upsert   long-term write
  ├─3─ MemoryRetriever.select(message, all user memories, previous user msg)
  ├─4─ prompt_builder → LLMClient.generate(system, history + message)
  │        └─ on LLMError → graceful fallback reply (llm_fallback: true)
  └─5─ persist user + assistant messages
```

Design points:

- **Layers depend on interfaces, not implementations.** `ChatService` receives its LLM,
  repositories, extractor and retriever through the constructor. `create_app(settings, llm)`
  lets tests inject a `MockLLM` and a temp database, with no monkey-patching.
- **The LLM is isolated** behind a two-method `LLMClient` protocol (`generate`,
  `generate_json`). Gemini lives entirely in `app/llm/gemini_client.py`; switching provider
  means adding one file there.
- **Memories are extracted before generation**, so a fact stated in the current message
  ("…and I prefer Hindi") already shapes this reply.
- **History is scoped by `(user_id, session_id)`**, so sessions and users never leak into each other.

### Storage (SQLite)

| Table | Purpose | Key columns |
|---|---|---|
| `messages` | Per-session history | `user_id, session_id, role, content`, indexed on `(user_id, session_id, id)` |
| `memories` | Per-user long-term facts | `user_id, key, category, value, confidence, created_at, updated_at`, **`UNIQUE(user_id, key)`** |

---

## 3. Memory: storage and retrieval

### What gets stored

Each memory occupies a named **slot** (`key`) and has a `category` used for retrieval:

| Kind | Example key | Example value |
|---|---|---|
| Preference | `language_preference` | Prefers responses in Hindi |
| Goal / plan | `career_goal`, `finance_goal`, `relationship_goal` | I'm planning to switch jobs next year |
| Interest | `interest:painting` | Interested in painting |
| Personal fact | `occupation`, `employer`, `location`, `relationship_status`, `family:kid` | Occupation: software engineer |
| Astro profile | `birth_date`, `birth_time`, `birth_place`, `zodiac_sign` | Born on 12 March 1995 |

**Not everything is stored.** Questions, greetings, small talk and requests ("I want to know
my horoscope") produce no memory. Goals and interests come only from *statements*.
Explicit preferences are also caught inside questions ("Can you answer in Hindi?").

**Corrections.** Because of `UNIQUE(user_id, key)`, a new value for the same slot overwrites
the old one: "Actually, I prefer English" replaces the Hindi preference. The newest
statement is treated as the truth.

**Confidence.** Each memory carries a confidence: explicit patterns 0.85–0.9, interests
0.75, inferred goals 0.6–0.7. In `llm` mode the LLM scores its own extractions, and any
below 0.5 are dropped. Confidence also breaks ties in retrieval.

### How it is extracted (`MEMORY_EXTRACTOR`)

| Mode | How | Trade-off |
|---|---|---|
| `rules` (default) | Regex patterns for preferences/facts; clause-level goal detection (plan markers + topic lexicon) | Deterministic, free, no added latency, fully tested; misses unusual phrasing |
| `llm` | Gemini returns JSON constrained by a JSON schema; keys and confidence are re-validated. Falls back to `rules` if the call fails | Handles any phrasing and writes normalised values ("Plans to switch jobs next year"); one extra LLM call per message |

Rules are the default because they make the core behaviour reliable, testable and free.
The two modes are not merged: they name the same fact differently (`interest:painting` vs
`interest:painting_weekends`), so a union would store duplicates.

### How it is retrieved (`MemoryRetriever`)

Simple, explainable keyword/topic scoring (no embeddings, as the brief allows):

1. **Always include** `language_preference` and `name`: they affect *how* to answer, whatever the topic.
2. **Topic match (+3):** the question's topics (from the shared lexicon in `topics.py`) are
   compared with the memory's category plus the topics found in its value.
3. **Keyword overlap (+1.5 per shared meaningful word)**, after removing stopwords. This
   catches matches the lexicon doesn't know ("Is painting a good side income?").
4. Memories scoring **below 1.5 are excluded**; the rest are ranked and capped at `MEMORY_TOP_K`.
5. **Follow-ups** ("Why do you say that?") have no topic of their own, so the retriever
   borrows the topics of the previous user message in the session.
6. **Recall questions** without a topic ("What do you remember about me?") return all
   memories. With a topic ("…about my career plans?") they are filtered by it.

Extraction and retrieval share one lexicon, so they always agree on topics. The response includes `context_used` (memory keys) and `context_details` (value, score and
*why* each memory was chosen), which makes retrieval easy to debug.

### Conversation history

The last `HISTORY_MAX_MESSAGES` messages of the session (default 6 ≈ 3 turns) are sent as
real chat turns, not pasted into the prompt. That is enough for follow-ups without sending
the whole conversation. If the LLM fails, the fallback reply is *not* stored, so it can't
pollute later context.

---

## 4. API

| Method | Path | Description |
|---|---|---|
| `POST` | `/chat` | Send a message, get a personalised reply |
| `GET` | `/users/{user_id}/memories` | Inspect stored memories |
| `GET` | `/sessions/{session_id}/history?user_id=…` | Inspect session history |
| `GET` | `/health` | Liveness |

### Sample requests and responses

Real output from the running server with Gemini (`gemini-3.5-flash`), produced by
`./scripts/demo.sh` (IDs renamed to match the brief). Long Hindi replies are shortened with `…`.

**1. User shares a goal and a preference** (both saved, and used immediately):

```bash
curl -s localhost:8000/chat -H 'Content-Type: application/json' -d '{
  "user_id": "user-123", "session_id": "session-456",
  "message": "I'\''m planning to switch jobs next year, and I prefer advice in Hindi."
}'
```
```json
{
  "user_id": "user-123",
  "session_id": "session-456",
  "response": "नमस्ते! अगले साल जॉब स्विच (Job switch) करने का आपका फैसला एक बहुत ही महत्वपूर्ण कदम है। …",
  "context_used": ["language_preference", "career_goal"],
  "context_details": [
    {"key": "language_preference", "value": "Prefers responses in Hindi", "score": 10.9, "reason": "profile: always relevant"},
    {"key": "career_goal", "value": "I'm planning to switch jobs next year", "score": 6.7, "reason": "topic: career; keywords: jobs, switch"}
  ],
  "memories_saved": ["language_preference", "career_goal"],
  "history_messages_used": 0,
  "llm_fallback": false
}
```

**2. An unrelated interest is saved:** `"I also love painting on weekends."` →
`"memories_saved": ["interest:painting_weekends"]`

**3. Career question:** goal + language used, the painting *memory* excluded:

```json
{
  "user_id": "user-123",
  "session_id": "session-456",
  "response": "नमस्ते! करियर में अगले साल के बड़े बदलाव को ध्यान में रखते हुए, आपको मुख्य रूप से इन 3 बातों पर ध्यान केंद्रित (focus) करना चाहिए:\n\n1. **स्किल्स और ट्रेंड्स (Skill Upgradation):** … \n2. **नेटवर्किंग और रणनीति:** … \n3. **मानसिक संतुलन (Work-Life Balance):** …",
  "context_used": ["language_preference", "career_goal"],
  "context_details": [
    {"key": "language_preference", "value": "Prefers responses in Hindi", "score": 10.9, "reason": "profile: always relevant"},
    {"key": "career_goal", "value": "I'm planning to switch jobs next year", "score": 3.7, "reason": "topic: career"}
  ],
  "memories_saved": [],
  "history_messages_used": 4,
  "llm_fallback": false
}
```
(Gemini still mentions painting here because it was said two turns earlier in the *same
session's history*. Long-term retrieval correctly left the painting memory out.)

**4. Follow-up:** `"Why do you say that?"`. The last 6 messages are sent, and the career
topic is borrowed from the previous question:

```json
{
  "response": "नमस्ते! मैंने यह सलाह इसलिए दी क्योंकि:\n\n1. **ज्योतिषीय संतुलन:** … \n2. **सफलता के लिए तैयारी (बुध का प्रभाव):** … \n3. **व्यावहारिक दृष्टिकोण:** …",
  "context_used": ["language_preference", "career_goal"],
  "context_details": [
    {"key": "language_preference", "value": "Prefers responses in Hindi", "score": 10.9, "reason": "profile: always relevant"},
    {"key": "career_goal", "value": "I'm planning to switch jobs next year", "score": 3.7, "reason": "topic: career; via previous question"}
  ],
  "memories_saved": [],
  "history_messages_used": 6,
  "llm_fallback": false
}
```

**5. New session:** `"What do you remember about my career plans?"`, sent with
`"session_id": "session-789"`:

```json
{
  "user_id": "user-123",
  "session_id": "session-789",
  "response": "मुझे याद है कि आपने बताया था कि आप अगले साल अपनी नौकरी बदलने (job switch) की योजना बना रहे हैं। \n\nक्या आप इस करियर बदलाव के सही समय या इससे जुड़े किसी सवाल पर ज्योतिषीय मार्गदर्शन चाहते हैं? मैं आपकी मदद के लिए यहाँ हूँ!",
  "context_used": ["language_preference", "career_goal"],
  "context_details": [
    {"key": "language_preference", "value": "Prefers responses in Hindi", "score": 10.9, "reason": "profile: always relevant"},
    {"key": "career_goal", "value": "I'm planning to switch jobs next year", "score": 3.7, "reason": "topic: career"}
  ],
  "memories_saved": [],
  "history_messages_used": 0,
  "llm_fallback": false
}
```
(*"I remember you told me you're planning to change jobs next year…"*)
`history_messages_used: 0` shows the goal came from long-term memory, not session history.

**6. LLM unavailable** (e.g. Gemini returns 503/429 after retries): HTTP 200 with a friendly
fallback, memories still saved:

```json
{"response": "I'm having trouble connecting to my guidance engine right now. I've noted what you shared, so please ask again in a moment.", "llm_fallback": true, "memories_saved": ["language_preference", "career_goal"]}
```

---

## 5. Tests

`pytest -q` runs 41 tests, all offline:

| File | Covers |
|---|---|
| `tests/test_chat_api.py` | End-to-end through HTTP: the brief's scenario, memory across sessions, follow-ups, **irrelevant memories kept out of the LLM prompt**, history limits and isolation, corrections, LLM fallback |
| `tests/test_memory.py` | What is and isn't extracted, LLM extraction fallback, retrieval scoring |
| `tests/test_gemini_client.py` | The Gemini request format and error handling, using a fake SDK client |

`MockLLM` records every call, so tests check what context actually reached the LLM.

---

## 6. Engineering decisions and trade-offs

- **Rules by default, LLM extraction optional.** Rules are deterministic, cheap and
  testable, which matters most for "is the right thing remembered?". The cost is recall on
  unusual phrasing; `MEMORY_EXTRACTOR=llm` covers that and falls back to rules, so the LLM
  is never a single point of failure.
- **One slot per key (`career_goal`, `finance_goal`, …).** This makes corrections trivial and
  stops duplicates piling up. The trade-off: a user with two distinct career goals keeps only
  the latest. A list-valued slot or LLM-driven merge would fix that.
- **Rule-based values are stored in the user's own words** ("I'm planning to switch jobs
  next year") instead of being rewritten by regex, which would garble grammar. The LLM
  extractor writes normalised third-person values.
- **Keyword/topic retrieval instead of embeddings.** It is transparent (every selection
  carries a `reason`), needs no infrastructure, and fits a small number of memories per
  user. Synonyms outside the lexicon are the weak spot. The `MemoryRetriever.select`
  interface would let an embedding-based retriever drop in later.
- **Full history stored, but only a short window sent, with no summarisation.** Every
  message is kept in SQLite, but only the last 6 (about 3 turns) go to the LLM, as the brief
  suggests. Durable facts such as goals and preferences are extracted into long-term memory
  when they are said, so they don't depend on the window. The trade-off: in a very long
  session, conversational detail that isn't a saved fact (e.g. advice the assistant gave 10
  turns ago) drops out of view. The fix would be a rolling summary of older turns sent
  alongside the recent ones. I left it out because it costs an extra LLM call per summary,
  the brief marks summarisation optional, and it doesn't change the required behaviour.
- **Synchronous extraction on the request path.** This guarantees a fact applies to the
  same turn. With LLM extraction it adds latency; a production version could run extraction
  in a background task and accept a one-turn delay.
- **SQLite with a connection per unit of work.** Thread-safe under FastAPI's threadpool and
  plenty for this scope. Moving to Postgres only touches `storage/`.
- **A pinned Gemini model with low thinking.** In testing, `gemini-flash-latest` often
  returned 503/504 or took 30–60 s; `gemini-3.5-flash` at `thinking_level=low` answered in
  about 4 s. Transient 429/5xx errors are retried 3 times before the fallback reply.

### Optional enhancements implemented
- Updating a memory when the user corrects it (slot upsert)
- Confidence scoring with a minimum threshold
- Fallback handling when the LLM is unavailable (retries, then a graceful reply)

### What I'd do next
- Memory expiry/decay, e.g. down-rank goals not mentioned for months
- Multi-valued slots and LLM-assisted merge of conflicting facts
- Rolling summary of older turns for long sessions; async memory extraction
- Embedding retrieval behind the same `MemoryRetriever` interface once memory volume grows
