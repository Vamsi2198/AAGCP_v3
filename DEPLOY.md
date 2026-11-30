# Deploy — AAGCP-Vector PRO

This version fixes the two things that broke the previous deploy:
1. **No bundled environments.** `.gitignore` excludes `.conda/`, `myenv/`,
   `__pycache__/`. Only ~code ships, not 200 MB of local venvs.
2. **No torch.** The app uses the built-in embedder by default and OpenAI's
   API (if you set a key) — never local torch — so it fits free-tier RAM.

Dependency footprint: `numpy`, `pyyaml`, `reportlab` (+ `openai` only if a key
is set). That's it.

## Render (recommended, works on free tier)
1. Push this folder to GitHub (the `.gitignore` keeps envs out).
2. Render → New → Web Service → connect the repo.
3. Build: `pip install -r requirements.txt`   Start: `python server.py`
   (Or just use the included `render.yaml` blueprint.)
4. Render sets `$PORT`; the server binds it automatically.
5. (Optional) Set `OPENAI_API_KEY` in the dashboard to switch to API
   embeddings — otherwise it runs on the built-in embedder.

## Streamlit Community Cloud
This app is a plain HTTP server, not a Streamlit app, so prefer Render/Fly/
HF Spaces. If you specifically want Streamlit, the earlier greenfield console
is the Streamlit-shaped one; this PRO server is framework-free on purpose.

## Hugging Face Spaces (best if you want the REAL local embedder)
Spaces gives 16 GB RAM free. Use a Docker Space:
    FROM python:3.11-slim
    WORKDIR /app
    COPY . .
    RUN pip install -r requirements.txt sentence-transformers
    CMD ["python","server.py"]
Then swap `auto_embedder` for `SentenceTransformerEmbedder` if you want local
MiniLM instead of the API.

## Fly.io / Google Cloud Run
Both work with the same `python server.py` start command and a trivial
Dockerfile (as above, minus sentence-transformers unless you want it).
Cloud Run scales to zero — cheapest for an intermittent demo.

## Local
    pip install -r requirements.txt
    python server.py            # http://localhost:8000

## Endpoints
    GET  /            console UI
    GET  /health      embedder + detector coverage
    GET  /report.pdf  branded PII audit PDF (current scan)
    POST /connect     {size}     seed/connect a production index
    POST /scan                    uncapped PII inventory
    POST /clean                   re-embed poisoned subset in place
    POST /query       {role}      role-gated retrieval
    POST /erase       {subject}   reference-counted crypto-shred (gate-gated)
    POST /wipe                    delete all vectors (gate-gated)

## Action gate (/gate/*)
`/erase` and `/wipe` execute only on a signed `ALLOW` from the pre-execution
action gate (`aagcp/gate`); otherwise the decision (`DENY` / `HOLD_FOR_APPROVAL`
/ `INCONCLUSIVE_UNMEASURED`) is returned and nothing runs. Every decision is
ed25519-signed and hash-chained into `gate_attestation.json` (override with
`AAGCP_GATE_LOG`; on Render mount a persistent disk and point it there, the
default path does not survive deploys).

    POST /gate/evaluate        {kind, subject, params?}  dry decision
    POST /gate/close_erasure   {action_id, attestation_class}  G3 join
    GET  /gate/policy          current policy + chain status
    GET  /gate/decisions       full signed audit trail
    GET  /gate/verify_chain    tamper check on the chain

Env knobs: `AAGCP_GATE_AUTONOMY_TIER` (highest risk tier the agent may run
alone, default 2), `AAGCP_GATE_BLAST` (reach above which an action is
elevated, default 100).

## Going to a REAL vector DB
Swap `InMemoryConnector` in `server.py` for `PineconeConnector` /
`QdrantConnector` / `PgVectorConnector` from `aagcp/store/connectors.py`.
The endpoints don't change. See `SMOKE_TEST.md` for the one-line setup per
backend, and install the matching client + (optionally) Presidio for full
global name/address detection.

Pinecone document-schema indexes use the Documents API automatically. The app
supports either a `dense_vector` field or a string field with Pinecone
integrated embeddings. It scans and cleans every declared string field. If
there is no unique integrated-embedding field or source-text field, set
`PINECONE_TEXT_FIELD` in Render; for dense-vector indexes with multiple vector
fields, set `PINECONE_VECTOR_FIELD`. The SDK requirement is Pinecone v10 or
later; upgrading it alone does not help if an older app version still calls the
vectors API.
```
```
