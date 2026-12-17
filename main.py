import os
import json
import uuid
import asyncio
import logging
from pathlib import Path
from typing import Optional

import tiktoken
from dotenv import load_dotenv
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request
from fastapi.responses import JSONResponse
from openai import AsyncOpenAI, APITimeoutError, APIConnectionError, APIError, RateLimitError

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)
load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("OPENAI_API_KEY", "")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
LLM_TIMEOUT = int(os.getenv("LLM_TIMEOUT", "20"))
MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
MAX_FILE_SIZE_MB = int(os.getenv("MAX_FILE_SIZE_MB", "2"))
MAX_RESUME_TOKENS = int(os.getenv("MAX_RESUME_TOKENS", "12000"))
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "10"))
MAX_CONCURRENT_REQUESTS = int(os.getenv("MAX_CONCURRENT_REQUESTS", "3"))
INPUT_COST_PER_1M = float(os.getenv("INPUT_COST_PER_1M", "0.15"))
OUTPUT_COST_PER_1M = float(os.getenv("OUTPUT_COST_PER_1M", "0.60"))

logging.basicConfig(
    filename=OUTPUT_DIR / "analyzer_api.log",
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger(__name__)
app = FastAPI(title="Resume Analyzer API", version="1.0.0")


@app.middleware("http")
async def add_request_id(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    try:
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        logger.info("request_id=%s method=%s path=%s status=%s",
                    request_id, request.method, request.url.path, response.status_code)
        return response
    except Exception:
        logger.exception("request_id=%s unhandled request error", request_id)
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error", "request_id": request_id},
            headers={"X-Request-ID": request_id},
        )


def count_tokens(value: str) -> int:
    try:
        encoding = tiktoken.encoding_for_model(MODEL)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(value))


def calculate_cost(input_tokens: int, output_tokens: int) -> float:
    return round(
        input_tokens / 1_000_000 * INPUT_COST_PER_1M
        + output_tokens / 1_000_000 * OUTPUT_COST_PER_1M,
        8,
    )


async def get_resume_text(resume_file: Optional[UploadFile], resume_text: Optional[str]):
    if resume_file and resume_text:
        raise HTTPException(400, "Provide either resume_file or resume_text, not both.")
    if not resume_file and not resume_text:
        raise HTTPException(400, "Please provide a resume file or resume text.")

    if resume_file:
        filename = resume_file.filename or ""
        if Path(filename).suffix.lower() != ".txt":
            raise HTTPException(415, "Only TXT resume files are supported.")
        if resume_file.content_type not in ("text/plain", "application/octet-stream", None):
            raise HTTPException(415, "Unsupported file content type. Upload a TXT file.")
        raw = await resume_file.read(MAX_FILE_SIZE_MB * 1024 * 1024 + 1)
        if len(raw) > MAX_FILE_SIZE_MB * 1024 * 1024:
            raise HTTPException(413, f"File size exceeds {MAX_FILE_SIZE_MB} MB limit.")
        try:
            resume_text = raw.decode("utf-8")
        except UnicodeDecodeError:
            raise HTTPException(400, "Resume file must use UTF-8 encoding.")

    if not resume_text or not resume_text.strip():
        raise HTTPException(400, "Resume content cannot be empty.")

    token_count = count_tokens(resume_text)
    if token_count > MAX_RESUME_TOKENS:
        raise HTTPException(413, f"Resume exceeds the {MAX_RESUME_TOKENS}-token limit.")
    return resume_text, token_count


def validate_result(data: dict) -> dict:
    required = ("candidate_name", "score", "matched_skills", "missing_skills", "reasoning")
    if not isinstance(data, dict):
        raise ValueError("LLM response must be a JSON object.")
    for key in required:
        if key not in data:
            raise ValueError(f"Missing field: {key}")
    if not isinstance(data["candidate_name"], str):
        raise ValueError("candidate_name must be a string.")
    if isinstance(data["score"], bool) or not isinstance(data["score"], (int, float)) or not 0 <= data["score"] <= 100:
        raise ValueError("score must be between 0 and 100.")
    for key in ("matched_skills", "missing_skills"):
        if not isinstance(data[key], list) or not all(isinstance(x, str) for x in data[key]):
            raise ValueError(f"{key} must be a list of strings.")
    if not isinstance(data["reasoning"], str):
        raise ValueError("reasoning must be a string.")
    return data


def build_prompt(resume_text: str, job_description: str) -> str:
    # Prompt improvement: require evidence-based extraction and prohibit inferred skills.
    return f"""
You are a careful resume-to-job-description analyst.
Extract skills ONLY when explicitly stated in the resume. Do not infer a skill
from a job title, project outcome, employer, or unrelated wording. Normalize
obvious variants (for example, "PostgreSQL" and "Postgres") consistently.
Compare the explicitly evidenced resume skills with the job description.
A skill is matched only if the resume contains clear evidence for it.
Do not invent candidate details, skills, qualifications, or experience.
Return ONLY valid JSON with exactly these fields:
{{
  "candidate_name": "string or Not provided",
  "score": 0,
  "matched_skills": ["explicitly evidenced matching skills"],
  "missing_skills": ["important job skills not evidenced in the resume"],
  "reasoning": "brief evidence-based explanation"
}}
Score must be a number from 0 to 100.
RESUME:
{resume_text}
JOB DESCRIPTION:
{job_description}
"""


async def analyze_with_llm(resume_text: str, job_description: str, request_id: str):
    if not API_KEY or API_KEY == "your_openai_api_key_here":
        raise HTTPException(503, "LLM service is not configured. Check OPENAI_API_KEY.")

    prompt = build_prompt(resume_text, job_description)
    last_error = None

    async with AsyncOpenAI(api_key=API_KEY, timeout=LLM_TIMEOUT, max_retries=0) as client:
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                response = await client.chat.completions.create(
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": "Return only valid JSON."},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0,
                    response_format={"type": "json_object"},
                )
                content = response.choices[0].message.content
                result = validate_result(json.loads(content or ""))
                usage = response.usage
                input_tokens = usage.prompt_tokens
                output_tokens = usage.completion_tokens
                result.update({
                    "token_usage": {
                        "input_tokens": input_tokens,
                        "output_tokens": output_tokens,
                        "total_tokens": usage.total_tokens,
                    },
                    "estimated_cost_usd": calculate_cost(input_tokens, output_tokens),
                    "request_id": request_id,
                })
                return result
            except RateLimitError as exc:
                last_error = exc
                if getattr(exc, "code", None) == "insufficient_quota":
                    raise HTTPException(503, "LLM API quota exhausted. Check API billing.")
                logger.warning("request_id=%s attempt=%s rate_limit", request_id, attempt)
            except (APITimeoutError, APIConnectionError) as exc:
                last_error = exc
                logger.warning("request_id=%s attempt=%s timeout_or_connection", request_id, attempt)
            except (json.JSONDecodeError, ValueError) as exc:
                last_error = exc
                logger.warning("request_id=%s attempt=%s invalid_json_or_schema", request_id, attempt)
            except APIError as exc:
                last_error = exc
                logger.exception("request_id=%s API error", request_id)
                if attempt == MAX_RETRIES:
                    raise HTTPException(502, "LLM service returned an API error.")
            if attempt < MAX_RETRIES:
                await asyncio.sleep(2 ** (attempt - 1))

    if isinstance(last_error, (APITimeoutError, APIConnectionError)):
        raise HTTPException(503, "LLM service timed out or is temporarily unavailable.")
    if isinstance(last_error, RateLimitError):
        raise HTTPException(503, "LLM rate limit reached. Please try again later.")
    raise HTTPException(502, "LLM returned invalid JSON after retries.")


@app.get("/health")
async def health():
    return {"status": "healthy", "service": "Resume Analyzer API", "model": MODEL}


@app.post("/analyze")
async def analyze(
    request: Request,
    resume_file: Optional[UploadFile] = File(None),
    resume_text: Optional[str] = Form(None),
    job_description: str = Form(...),
):
    if not job_description.strip():
        raise HTTPException(400, "Job description cannot be empty.")
    resume, token_count = await get_resume_text(resume_file, resume_text)
    result = await analyze_with_llm(resume, job_description, request.state.request_id)
    result["resume_tokens"] = token_count
    return result


@app.post("/analyze-batch")
async def analyze_batch(
    request: Request,
    files: list[UploadFile] = File(...),
    job_description: str = Form(...),
):
    if not job_description.strip():
        raise HTTPException(400, "Job description cannot be empty.")
    if not files:
        raise HTTPException(400, "Upload at least one resume.")
    if len(files) > MAX_BATCH_SIZE:
        raise HTTPException(413, f"Maximum {MAX_BATCH_SIZE} files are allowed.")

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

    async def process_one(file):
        async with semaphore:
            try:
                resume, token_count = await get_resume_text(file, None)
                result = await analyze_with_llm(resume, job_description, request.state.request_id)
                result["filename"] = file.filename
                result["resume_tokens"] = token_count
                return {"status": "success", "result": result}
            except HTTPException as exc:
                return {"status": "failed", "filename": file.filename,
                        "status_code": exc.status_code, "message": exc.detail}

    results = await asyncio.gather(*(process_one(f) for f in files))
    return {"request_id": request.state.request_id, "total_files": len(files), "results": results}
