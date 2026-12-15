# Schoolmate Chatbot API (FastAPI)

Replaces the old logic embedded in `chatbot.php`. This service is stateless,
multi-tenant aware, and never talks to the browser directly — see
`php_updates/README_INTEGRATION.md` for the PHP side.

## How a question is answered

```
message
  │
  ├─ 1. moderation.py   -> refuse instantly: password requests, or a
  │                          student asking about another student
  ├─ 2. language_service -> detects French or English from each user message;
  │       intent_service   identifies personal requests (attendance, courses,
  │       + context_builder grades, semester average/validation, retakes,
  │                          teacher for a subject, payment...) and reads only
  │                          the authenticated user's permitted DB records
  ├─ 3. rag_service      -> retrieves relevant passages from institute
  │                          documents using embeddings plus keyword/title
  │                          matching and focused French/English synonyms
  ├─ 4. announcements / faq_service -> live announcements or managed FAQs
  └─ 5. llm_service      -> Groq (or configured provider) for grounded
                              document responses and general-knowledge fallback
```

Document chunks and FAQ question keys are embedded locally with
`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` and indexed in
Qdrant using cosine similarity. FAQ answers remain in MySQL and are fetched
after a matching question is found. Qdrant separates document and FAQ points
and scopes searches by the signed tenant database name. The embedding model is
downloaded the first time content is indexed, then cached on disk.
For document questions, keyword/title matches are combined with semantic
results so exact programme and specialty names can still be found when the
wording differs; documents are searched before FAQs and the general LLM
fallback. If more relevant document passages are available, the chatbot offers
to display the rest.

Every DB-backed answer is optionally "polished" by the LLM for tone, but the
LLM is explicitly instructed to use ONLY the numbers it's given — it never
invents a grade or a balance. Student course and grade questions can include
an academic year and semester; without a year, course lists include available
years and grade lists include all recorded years. Semester averages default to
the student's current academic year when no year is specified.

The chatbot answers in the language of the latest message (French or English),
including translating FAQ/document content when needed. Attendance reports ask
for a month and year when the period is missing, show confirmed attendance
separately from unconfirmed sessions, and paginate larger reports with a
yes/no continuation prompt. Recent turns and clarification flows are retained
per user for 30 minutes so follow-up messages and multi-message request drafts
can be understood in context. A student's specialty and level are read from
their authenticated profile when drafting an administrative request. The
academic year in a draft follows the existing August-to-July convention.

## Setup

```bash
cd schoolmate_chatbot_api
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # fill in DB creds, JWT_SECRET, GROQ/OPENAI keys
# Start the local Qdrant service first, then run the API:
docker compose up -d qdrant
uvicorn main:app --reload
```

`JWT_SECRET` **must** be identical to the one set in `chatbot_client.php` on
the PHP side — it's how the two services trust each other.

## Database changes

Run `migrations/001_chatbot_tables.sql` and
`migrations/002_chatbot_conversation_state.sql` on **every tenant database**
(`universities.db_name`), and fold them into whatever script creates a new
university's database, so new tenants get the chatbot tables automatically.

After upgrading, reindex existing content in each tenant database by calling
`POST /admin/documents/reindex` and `POST /admin/faqs/reindex` with that
tenant's admin JWT. New documents and FAQ entries are embedded automatically
when created or edited. Reindex both content types after changing the embedding
model.

## Container and continuous deployment

Run the API locally with Docker Compose:

```bash
cp .env.example .env
# Fill in the values in .env, then:
docker compose up --build
```

Compose starts both the API and Qdrant. Qdrant data and the downloaded
embedding model are stored in named Docker volumes; the Qdrant HTTP port is
published only on localhost. The API listens on port `8000` by default. Compose
publishes it on `PORT` (or `8000` if `PORT` is unset). Never commit `.env`.
For a non-Compose deployment, set `QDRANT_URL` to a reachable, persistent
Qdrant instance, and configure `QDRANT_API_KEY` when that instance requires it.
Keep Qdrant private; it contains the tenant-scoped vector index.

Every push to GitHub and every pull request targeting `master` runs the
validation: GitHub Actions builds the Docker image and starts it with a test
`JWT_SECRET`, then checks `GET /health`. Only a push to `master` triggers
Render, and only after the checks pass.

To enable gated deployment:

1. Configure the Render web service to use the repository's **Docker** runtime
   and its `Dockerfile`. If the current Render service uses a different
   runtime, create a Docker web service for this repository.
2. Turn off Render's automatic deploy-on-push setting so it cannot deploy
   before GitHub Actions has validated the changes.
3. Create a Render deploy hook for the service. Add its URL in the GitHub
   repository under **Settings → Secrets and variables → Actions** as the
   `RENDER_DEPLOY_HOOK` secret.
4. Add the API's production environment variables (including `JWT_SECRET`) to
   the Render service, and make sure GitHub Actions is enabled for the repo.

After that, merges or pushes to `master` validate first, then ask Render to
deploy. A pull request never triggers the deploy hook.

## Deploying

- **Render without GitHub Actions deployment gating**: use the Docker runtime
  described above, or configure the Python build command
  `pip install -r requirements.txt` and start command
  `uvicorn main:app --host 0.0.0.0 --port $PORT`. Add the environment variables
  in the dashboard, including `QDRANT_URL` for a persistent Qdrant service.
  Make sure the MySQL host's remote-access rules allow Render to connect.
- **PythonAnywhere**: upload the folder, create a virtualenv, install
  `requirements.txt`, and point the WSGI file at `main:app` via
  `a2wsgi`/`asgiref` (PythonAnywhere's free tier serves WSGI; wrap the ASGI
  app with `from a2wsgi import ASGIMiddleware` and expose that as
  `application`, or use their "Always-on task" + `uvicorn` on a paid plan
  which supports ASGI directly).

## Security notes baked into the code

- `db.py` only ever connects to the `db_name` found inside a **signed** JWT
  — a tampered or user-supplied db name is rejected before it reaches MySQL.
- No query in `context_builder.py` ever selects a password/secret column.
- `moderation.py` blocks password questions and cross-student lookups
  before any DB call is made, for every role.
- Admin/teacher-only endpoints (`routers/admin.py`) require `role in
  {admin, university}` from the JWT — never from a request field.
