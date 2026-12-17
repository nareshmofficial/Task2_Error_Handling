# Task 2 – Error Handling and Timeouts

## Features
- LLM timeout handling with configurable timeout.
- Retries for timeout/connection errors, rate limits and invalid JSON.
- Friendly 502/503 responses.
- TXT file type and maximum file-size validation.
- Resume token-limit validation with HTTP 413.
- Request ID middleware and response header.
- API key loaded from `.env`; never returned or logged.
- Bonus `/analyze-batch` endpoint with concurrency limit.

## Setup (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```
Edit `.env` and set your own `OPENAI_API_KEY`. Never commit `.env`.

## Run
```powershell
uvicorn main:app --reload
```
Open http://127.0.0.1:8000/docs and http://127.0.0.1:8000/health.

## Failure test expectations
| Failure case | Expected status |
|---|---:|
| Missing resume | 400 |
| Wrong file type (PDF) | 415 |
| File larger than configured limit | 413 |
| Resume above token limit | 413 |
| LLM timeout after retries | 503 |
| Rate limit after retries | 503 |
| Invalid JSON after retries | 502 |

These are expected outcomes, not measured results. Record actual responses after testing. Timeout, rate-limit and invalid-JSON cases require controlled mock tests or a suitable test service.

## Example curl
```bash
curl -X POST "http://127.0.0.1:8000/analyze" \
  -F "resume_text=Candidate: Asha. Skills: Python, SQL, Git." \
  -F "job_description=Need Python and SQL skills."
```

## Notes
- Successful LLM analysis requires a valid API key and available quota.
- `/health` does not call the LLM.
- Sample token-cost rates are placeholders; update them to current model pricing.
