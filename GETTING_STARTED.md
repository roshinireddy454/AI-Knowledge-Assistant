# Getting Started (Phase 2 — Environment Setup)

These are commands to run **yourself** in a terminal (PowerShell) inside the project folder. Nothing here has been run for you.

## 1. Open a terminal in the project folder

```powershell
cd "$env:USERPROFILE\Desktop\AI Knowledge Assistant"
```

## 2. Create a virtual environment

```powershell
python -m venv .venv
```

## 3. Activate it

```powershell
.venv\Scripts\Activate.ps1
```

If PowerShell blocks the script with an execution-policy error, use the `cmd` version instead: `.venv\Scripts\activate.bat`.

## 4. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

This will take a few minutes — `chromadb` and `langchain` pull in a fair number of sub-dependencies.

## 5. Create your real `.env` file

```powershell
Copy-Item .env.example .env
```

Then open `.env` and paste in your `GOOGLE_API_KEY` (see below for how to get one — free). Never commit this file.

### Getting a free Google API key

1. Go to https://aistudio.google.com/apikey
2. Sign in with a Google account
3. Click "Create API key" — no credit card required for the free tier
4. Paste the key into `.env` as `GOOGLE_API_KEY=...`

## 6. Verify the install

```powershell
python -c "import fastapi, chromadb, langchain, langchain_google_genai, pydantic_settings; print('environment OK')"
```

If that prints `environment OK` with no errors, Phase 2 is verified and we can move to Phase 3 (document ingestion).

## What exists so far

```
AI Knowledge Assistant/
├── app/
│   ├── core/config.py        ← env-based settings (Pydantic), real code
│   └── (api, models, services, rag, agents, utils — empty packages, filled in later phases)
├── data/
│   ├── documents/             ← uploaded files will land here
│   └── chroma/                ← ChromaDB's persistent storage
├── tests/
├── requirements.txt
├── pyproject.toml
├── .env.example
├── .gitignore
├── PHASE_1_ARCHITECTURE.md
└── ai_knowledge_assistant_blueprint.html
```

`app/main.py`, the API routes, services, RAG pipeline, and agent are intentionally **not** created yet — those arrive in Phases 3–8, one at a time.
