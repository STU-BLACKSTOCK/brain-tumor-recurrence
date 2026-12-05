# Backend (FastAPI)

    python -m venv .venv && .venv\Scripts\activate      # Windows  (Linux/macOS: source .venv/bin/activate)
    pip install -r requirements-dev.txt
    cp ../.env.example ../.env                          # optional
    uvicorn app.main:app --reload --port 8000           # run from the backend/ folder
    pytest                                              # run tests

Interactive API docs: http://localhost:8000/docs
