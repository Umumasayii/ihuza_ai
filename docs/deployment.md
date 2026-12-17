# Deployment

Ihuza AI ships as **one Docker container**. By default it serves the Streamlit dashboard, which
runs the FastAPI app in the same process. With `SERVICE=api`, it serves only the FastAPI service.

| Piece | File |
|---|---|
| Container recipe | `Dockerfile` (python:3.11-slim, non-root user, health check, port `$PORT`, default 7860) |
| Pinned runtime packages | `requirements-deploy.txt` (exact versions: the model is a pickle) |
| What goes in the image | code (`src/ihuza`, `api`, `app`), `src/artifacts/` (model 38 MB, metadata, SQLite db), one figure. **No raw data** |
| Bundle builder | `src/ihuza/pipeline/make_space.py` -> `dist/hf_space/` (about 55 MB; reference data only, no feedback) |
| Deploy script | `src/ihuza/pipeline/deploy_space.py` (Hugging Face Spaces) |

## 1. Build the artifacts (once, or after retraining)

```powershell
python -m ihuza.pipeline.build_data
python -m ihuza.pipeline.train_model     # saves the slim model (same rankings, about half the size)
python -m ihuza.pipeline.build_db
python -m ihuza.pipeline.make_space      # -> dist/hf_space/
```

## 2. Online: Hugging Face Spaces (free, builds the Dockerfile for you)

1. Create a free account at https://huggingface.co (you do this yourself).
2. Create an access token with **write** access: Settings -> Access Tokens.
3. Log in once on your laptop. Paste the token when asked; it is stored locally by Hugging Face.
   ```powershell
   pip install huggingface_hub
   hf auth login
   ```
4. Deploy. Use your own username; `ihuza-ai` is the Space name.
   ```powershell
   python -m ihuza.pipeline.deploy_space YOUR-HF-USERNAME/ihuza-ai
   ```
5. Open `https://huggingface.co/spaces/YOUR-HF-USERNAME/ihuza-ai`. The first build takes about
   3–6 minutes; the **Logs** tab shows progress. When it says *Running*, the app is live.

To redeploy after changes, run `python -m ihuza.pipeline.make_space` and then the deploy command again.

**No-terminal alternative:** create the Space on the website (SDK: **Docker**, blank template),
then go to *Files -> Add file -> Upload files* and drag in the *contents* of `dist/hf_space/`,
keeping the folder structure.

## 3. Local container (if Docker Desktop is installed)

```powershell
docker build -t ihuza-ai:1.0 .
docker run --rm -p 7860:7860 ihuza-ai:1.0                    # dashboard -> http://localhost:7860
docker run --rm -p 8000:7860 -e SERVICE=api ihuza-ai:1.0     # API -> http://localhost:8000/docs
```

## 4. Without Docker (what was tested)

The bundle was run in a **clean Python 3.11 environment** with only `requirements-deploy.txt`
installed, the same packages and start commands as the image:

| Check | Result |
|---|---|
| API `GET /health` | `{"status":"ok","model_loaded":true,"database_ok":true}` |
| Dashboard `/_stcore/health` | `ok`; page renders, all tabs load |
| `POST /match/tender` "supply of laptops and printers" | 3 IT suppliers with reasons |
| Feedback table in the bundle | empty (starts clean) |
| Model load time | about 1.3 s |

## Evidence checklist (course rubric)

- Health and version: `GET /health`, `GET /version` (model version, weights, test metrics).
- Monitoring: `GET /monitoring`, and the dashboard's *Feedback & monitoring* tab.
- Reproducible start: the commands above. Tests: `python -m pytest -q` (93 tests).

## Limits of this deployment

- **Feedback is not permanent on a free host.** Feedback and the request log live in
  `src/data/runtime/feedback.db` (`IHUZA_FEEDBACK_DB`), apart from the shipped reference data,
  and are reset when the host restarts. Download them from *Feedback -> Administrator* before
  restarting, or point `IHUZA_FEEDBACK_DB` at persistent storage.
- **Admin access.** Set `IHUZA_ADMIN_TOKEN` (environment variable, Space secret or Streamlit
  secret). Without it, comments, export and monitoring stay closed.
- **Demo service.** Optional rate limit: `IHUZA_RATE_LIMIT` (requests per minute per client).
  A real government deployment also needs user accounts, TLS on its own domain and a
  data-protection review.
- **Licence.** The model and database are derived from CC BY-NC-SA 4.0 data, so the Space
  carries the same licence, with credit to RPPA. Non-commercial use only.
