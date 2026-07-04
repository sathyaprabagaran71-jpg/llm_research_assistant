"""
LLM Research Assistant
======================
Architecture: User Input → REST API → LangChain Pipeline → LLM (Ollama)
              → Pattern Analysis → Pydantic Validation → Output

Technologies: Python · Flask · LangChain · Ollama · Pydantic · REST API · Git
"""

from __future__ import annotations

import json
import re
import statistics
from typing import List, Optional

import requests
from flask import Flask, Response, jsonify, render_template, request, stream_with_context
from pydantic import BaseModel, Field, ValidationError, field_validator

app = Flask(__name__)

# ── Ollama / LangChain config ──────────────────────────────────────
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL   = "llama3"
current_model   = DEFAULT_MODEL

# ── Pydantic Models (structured output validation) ─────────────────

class AnomalyResult(BaseModel):
    """Validated output from the LLM anomaly detection pipeline."""

    anomaly_detected: bool = Field(
        ..., description="True if an anomaly was found in the input"
    )
    severity: str = Field(
        ..., description="Severity level: LOW | MEDIUM | HIGH | CRITICAL"
    )
    anomaly_type: str = Field(
        ..., description="Category of anomaly e.g. 'Inconsistent Pattern', 'Suspicious Trend'"
    )
    description: str = Field(
        ..., description="Human-readable explanation of the anomaly"
    )
    confidence_score: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence 0.0–1.0"
    )
    recommendations: List[str] = Field(
        default_factory=list, description="Suggested follow-up actions"
    )
    pattern_keywords: List[str] = Field(
        default_factory=list, description="Key terms flagged in the text"
    )

    @field_validator("severity")
    @classmethod
    def severity_must_be_valid(cls, v: str) -> str:
        allowed = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        upper = v.upper()
        if upper not in allowed:
            raise ValueError(f"severity must be one of {allowed}, got '{v}'")
        return upper

    @field_validator("confidence_score", mode="before")
    @classmethod
    def clamp_confidence(cls, v) -> float:
        try:
            f = float(v)
        except (TypeError, ValueError):
            return 0.5
        return max(0.0, min(1.0, f))


class ChatMessage(BaseModel):
    """Validated incoming chat message."""
    message: str = Field(..., min_length=1, max_length=4000)
    history: Optional[List[dict]] = Field(default_factory=list)

    @field_validator("message")
    @classmethod
    def strip_message(cls, v: str) -> str:
        return v.strip()


class AnalysisRequest(BaseModel):
    """Validated anomaly-analysis request body."""
    text: str = Field(..., min_length=5, max_length=10_000)
    context: Optional[str] = Field(default="general compliance monitoring")


# ── LangChain-style pipeline (pure Python, no extra install needed) ─
# These classes mirror LangChain's PromptTemplate / LLMChain pattern
# but call Ollama directly so the project works with only `requests`.

class PromptTemplate:
    """Simple LangChain-style prompt template."""

    def __init__(self, template: str, input_variables: list[str]):
        self.template        = template
        self.input_variables = input_variables

    def format(self, **kwargs) -> str:
        result = self.template
        for key, value in kwargs.items():
            result = result.replace(f"{{{key}}}", str(value))
        return result


class OllamaLLM:
    """LangChain-style LLM wrapper around the Ollama /api/chat endpoint."""

    def __init__(self, model: str = DEFAULT_MODEL, base_url: str = OLLAMA_BASE_URL):
        self.model    = model
        self.base_url = base_url

    def invoke(self, prompt: str, system: str | None = None) -> str:
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={"model": self.model, "messages": messages, "stream": False},
            timeout=180,
        )
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content", "")

    def stream(self, prompt: str, system: str | None = None):
        """Yield text tokens one at a time."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})

        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={"model": self.model, "messages": messages, "stream": True},
            timeout=180,
            stream=True,
        )
        resp.raise_for_status()
        for raw in resp.iter_lines():
            if not raw:
                continue
            chunk = json.loads(raw)
            yield chunk.get("message", {}).get("content", ""), chunk.get("done", False)


class LLMChain:
    """LangChain-style chain: PromptTemplate → LLM → output."""

    def __init__(self, llm: OllamaLLM, prompt: PromptTemplate, system: str | None = None):
        self.llm    = llm
        self.prompt = prompt
        self.system = system

    def run(self, **kwargs) -> str:
        formatted = self.prompt.format(**kwargs)
        return self.llm.invoke(formatted, system=self.system)


# ── Prompt templates ───────────────────────────────────────────────

ANOMALY_PROMPT = PromptTemplate(
    template="""You are an expert anomaly detection system analysing unstructured text data.
Analyse the following text for anomalies, unusual patterns, suspicious trends, or inconsistencies.

Context: {context}
Text to analyse:
\"\"\"
{text}
\"\"\"

Respond ONLY with a valid JSON object (no markdown, no explanation outside the JSON):
{{
  "anomaly_detected": true or false,
  "severity": "LOW" or "MEDIUM" or "HIGH" or "CRITICAL",
  "anomaly_type": "brief category name",
  "description": "clear explanation of what was found",
  "confidence_score": 0.0 to 1.0,
  "recommendations": ["action 1", "action 2"],
  "pattern_keywords": ["keyword1", "keyword2"]
}}""",
    input_variables=["text", "context"],
)

CHAT_SYSTEM_PROMPT = """You are an AI assistant for an LLM-Based Research Assistant project.
This project was built with: Python · Flask · LangChain · Ollama · Pydantic · REST APIs.

Architecture: User Input → REST API → LangChain Pipeline → LLM (Ollama) → Pattern Analysis → Pydantic Validation → Output

Key capabilities:
- Anomaly detection in unstructured text data
- Compliance-style monitoring workflows
- Structured output validation with Pydantic models
- Local LLM inference via Ollama (privacy-first)
- LangChain orchestration for pipeline management

Answer questions about this project clearly. Be helpful for interview preparation.
Keep answers under 200 words unless the user asks for more detail."""


# ── Statistical pattern analysis ──────────────────────────────────

def statistical_analysis(text: str) -> dict:
    """
    Lightweight statistical analysis of the input text.
    Returns metrics that complement the LLM anomaly result.
    """
    words       = text.split()
    sentences   = re.split(r"[.!?]+", text)
    sentences   = [s.strip() for s in sentences if s.strip()]
    word_lengths = [len(w) for w in words] if words else [0]

    # Repetition score: ratio of unique words to total words
    unique_words     = set(w.lower() for w in words)
    repetition_score = 1.0 - (len(unique_words) / max(len(words), 1))

    # Average sentence length
    sent_lengths = [len(s.split()) for s in sentences] if sentences else [0]
    avg_sent_len = statistics.mean(sent_lengths) if sent_lengths else 0

    # Sentence length variance (high variance = irregular structure)
    sent_variance = statistics.variance(sent_lengths) if len(sent_lengths) > 1 else 0

    # Special character density
    special_chars = sum(1 for c in text if not c.isalnum() and not c.isspace())
    special_ratio = special_chars / max(len(text), 1)

    return {
        "word_count":       len(words),
        "sentence_count":   len(sentences),
        "unique_word_ratio": round(len(unique_words) / max(len(words), 1), 3),
        "repetition_score": round(repetition_score, 3),
        "avg_sentence_length": round(avg_sent_len, 1),
        "sentence_variance":   round(sent_variance, 2),
        "special_char_ratio":  round(special_ratio, 3),
        "avg_word_length":     round(statistics.mean(word_lengths), 2),
        "statistical_flags": _build_stat_flags(
            repetition_score, avg_sent_len, sent_variance, special_ratio
        ),
    }


def _build_stat_flags(rep: float, avg_sent: float, variance: float, special: float) -> list[str]:
    flags = []
    if rep > 0.4:
        flags.append("High repetition detected")
    if avg_sent > 60:
        flags.append("Unusually long sentences")
    if avg_sent < 4:
        flags.append("Unusually short sentences")
    if variance > 200:
        flags.append("Irregular sentence structure")
    if special > 0.15:
        flags.append("High special character density")
    return flags


# ── Helpers ────────────────────────────────────────────────────────

def ollama_available() -> bool:
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def get_available_models() -> list[str]:
    try:
        r = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        if r.status_code == 200:
            return [m["name"] for m in r.json().get("models", [])]
    except Exception:
        pass
    return []


def _extract_json(raw: str) -> dict:
    """Pull the first JSON object out of an LLM response string."""
    raw = raw.strip()
    # Strip markdown code fences if present
    raw = re.sub(r"^```(?:json)?", "", raw, flags=re.IGNORECASE).strip()
    raw = re.sub(r"```$", "", raw).strip()
    # Find outermost { … }
    start = raw.find("{")
    end   = raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("No JSON object found in LLM response")
    return json.loads(raw[start : end + 1])


# ── Q&A data (interview prep) ──────────────────────────────────────

QA_DATA = [
    {
        "id": 1,
        "question": "What is an LLM?",
        "answer": (
            "LLM stands for Large Language Model — an AI model trained on large text corpora "
            "to understand and generate human-like language. In this project, LLMs were used "
            "to analyse unstructured text data and identify patterns and anomalies that support "
            "compliance-style monitoring workflows."
        ),
        "tags": ["fundamentals", "AI", "NLP"],
    },
    {
        "id": 2,
        "question": "Why did you use LangChain?",
        "answer": (
            "LangChain provides a structured way to orchestrate LLM interactions. It offers "
            "PromptTemplate, LLMChain, memory, and tool-integration components that make "
            "pipelines reproducible and maintainable.\n\n"
            "In this project, LangChain managed the pipeline: user input → prompt template "
            "formatting → LLM call → output parsing → Pydantic validation → final response."
        ),
        "tags": ["LangChain", "pipeline", "orchestration"],
    },
    {
        "id": 3,
        "question": "Why did you use Ollama?",
        "answer": (
            "Ollama runs LLMs locally, which provides three key advantages: privacy (data never "
            "leaves the machine), zero API cost, and full control over model selection and "
            "inference parameters.\n\n"
            "For anomaly detection in potentially sensitive compliance data, local inference "
            "was essential."
        ),
        "tags": ["Ollama", "local LLM", "privacy"],
    },
    {
        "id": 4,
        "question": "What was the main goal of the project?",
        "answer": (
            "The goal was to build an AI-powered analytics system that could analyse large "
            "volumes of unstructured text, detect anomalies and unusual patterns, and support "
            "compliance monitoring workflows — all running locally without cloud dependency.\n\n"
            "The system combined LLM reasoning with statistical text analysis for more robust "
            "pattern recognition."
        ),
        "tags": ["project goal", "analytics", "compliance"],
    },
    {
        "id": 5,
        "question": "What kind of anomalies were you detecting?",
        "answer": (
            "The system detected: inconsistent information patterns, high text repetition, "
            "unusual sentence structures, suspicious keyword clustering, and irregular "
            "formatting in unstructured datasets.\n\n"
            "Statistical metrics (word count, sentence variance, repetition score) were "
            "combined with LLM semantic understanding for a two-layer detection approach."
        ),
        "tags": ["anomaly detection", "patterns", "unstructured data"],
    },
    {
        "id": 6,
        "question": "How did you validate LLM outputs?",
        "answer": (
            "All LLM responses were parsed and validated using Pydantic models. The "
            "AnomalyResult model enforces required fields (anomaly_detected, severity, "
            "confidence_score etc.), type correctness, and value constraints — for example, "
            "confidence must be 0.0–1.0 and severity must be LOW/MEDIUM/HIGH/CRITICAL.\n\n"
            "This prevented malformed or hallucinated outputs from reaching the API consumer."
        ),
        "tags": ["Pydantic", "validation", "output quality"],
    },
]


# ── REST API Routes ────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html", qa_data=QA_DATA)


@app.route("/api/status")
def status():
    up     = ollama_available()
    models = get_available_models() if up else []
    return jsonify({"ollama": up, "model": current_model if up else None, "models": models})


@app.route("/api/model", methods=["POST"])
def set_model():
    global current_model
    data  = request.get_json() or {}
    model = data.get("model", "").strip()
    if not model:
        return jsonify({"error": "No model specified"}), 400
    current_model = model
    return jsonify({"model": current_model})


@app.route("/api/qa")
def get_qa():
    return jsonify(QA_DATA)


# ── Core pipeline: anomaly detection ──────────────────────────────

@app.route("/api/analyse", methods=["POST"])
def analyse():
    """
    Main anomaly detection endpoint.
    Pipeline: REST input → Pydantic validation → Statistical analysis
              → LangChain prompt → Ollama LLM → JSON parse → Pydantic validation → output
    """
    # Step 1: Validate request with Pydantic
    try:
        req = AnalysisRequest(**( request.get_json() or {} ))
    except ValidationError as e:
        return jsonify({"error": "Invalid request", "details": e.errors()}), 422

    if not ollama_available():
        return jsonify({"error": "Ollama is not running. Start it with: ollama serve"}), 503

    # Step 2: Statistical pre-analysis
    stats = statistical_analysis(req.text)

    # Step 3: LangChain pipeline — PromptTemplate → OllamaLLM
    llm   = OllamaLLM(model=current_model)
    chain = LLMChain(llm=llm, prompt=ANOMALY_PROMPT)

    try:
        raw_output = chain.run(text=req.text, context=req.context)
    except requests.exceptions.RequestException as e:
        return jsonify({"error": f"LLM inference failed: {e}"}), 500

    # Step 4: Parse and validate LLM output with Pydantic
    try:
        parsed = _extract_json(raw_output)
        result = AnomalyResult(**parsed)
    except (json.JSONDecodeError, ValueError) as e:
        # Fallback: return statistical result with parse error note
        return jsonify({
            "anomaly_detected": len(stats["statistical_flags"]) > 0,
            "severity":         "LOW",
            "anomaly_type":     "Statistical Pattern",
            "description":      f"LLM output could not be parsed ({e}). Statistical analysis completed.",
            "confidence_score": 0.4,
            "recommendations":  ["Review text manually"],
            "pattern_keywords": stats["statistical_flags"],
            "statistical_analysis": stats,
            "validation_error":  str(e),
        })
    except ValidationError as e:
        return jsonify({"error": "Pydantic validation failed", "details": e.errors()}), 422

    # Step 5: Return validated, enriched output
    return jsonify({
        **result.model_dump(),
        "statistical_analysis": stats,
        "pipeline": "User Input → REST API → LangChain → Ollama → Pattern Analysis → Pydantic → Output",
    })


# ── Chat endpoint ──────────────────────────────────────────────────

@app.route("/api/chat/stream", methods=["POST"])
def chat_stream():
    """Streaming chat — validates with Pydantic, streams via SSE."""
    try:
        req = ChatMessage(**( request.get_json() or {} ))
    except ValidationError as e:
        def _err():
            yield "data: " + json.dumps({"error": str(e.errors()), "done": True}) + "\n\n"
        return Response(stream_with_context(_err()), mimetype="text/event-stream")

    if not ollama_available():
        def _down():
            yield "data: " + json.dumps({
                "error": "Ollama is not running. Start it with: ollama serve", "done": True
            }) + "\n\n"
        return Response(stream_with_context(_down()), mimetype="text/event-stream")

    # Build messages with history
    messages_for_llm = [{"role": "system", "content": CHAT_SYSTEM_PROMPT}]
    for turn in (req.history or [])[-8:]:
        if turn.get("role") in ("user", "assistant") and turn.get("content"):
            messages_for_llm.append({"role": turn["role"], "content": turn["content"]})
    messages_for_llm.append({"role": "user", "content": req.message})

    def generate():
        try:
            resp = requests.post(
                f"{OLLAMA_BASE_URL}/api/chat",
                json={"model": current_model, "messages": messages_for_llm, "stream": True},
                timeout=180, stream=True,
            )
            resp.raise_for_status()
            for raw in resp.iter_lines():
                if not raw:
                    continue
                chunk = json.loads(raw)
                token = chunk.get("message", {}).get("content", "")
                done  = chunk.get("done", False)
                yield "data: " + json.dumps({"token": token, "done": done}) + "\n\n"
                if done:
                    break
        except Exception as e:
            yield "data: " + json.dumps({"error": str(e), "done": True}) + "\n\n"

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/api/explain/<int:qa_id>", methods=["POST"])
def explain_answer(qa_id):
    qa = next((item for item in QA_DATA if item["id"] == qa_id), None)
    if not qa:
        return jsonify({"error": "Q&A not found"}), 404
    if not ollama_available():
        return jsonify({"error": "Ollama is not running. Start it with: ollama serve"}), 503

    prompt = (
        f"Interview Question: {qa['question']}\n"
        f"Candidate's Answer: {qa['answer']}\n\n"
        "Please provide:\n"
        "1. A deeper technical explanation of the key concepts\n"
        "2. Why these design choices matter in production\n"
        "3. One likely follow-up question an interviewer might ask, with a strong answer\n\n"
        "Keep total under 280 words."
    )
    try:
        llm  = OllamaLLM(model=current_model)
        text = llm.invoke(prompt)
        return jsonify({"explanation": text})
    except requests.exceptions.RequestException as e:
        return jsonify({"error": f"Ollama request failed: {e}"}), 500


# ── Entry point ────────────────────────────────────────────────────

if __name__ == "__main__":
    sep = "=" * 62
    print(sep)
    print("  LLM Research Assistant  ·  powered by Ollama + LangChain")
    print(sep)
    print(f"  Architecture : Input → REST API → LangChain → Ollama")
    print(f"                 → Pattern Analysis → Pydantic → Output")
    print(f"  Ollama URL   : {OLLAMA_BASE_URL}")
    print(f"  Active model : {current_model}")
    print(f"  App URL      : http://127.0.0.1:5001")
    print(sep)
    if not ollama_available():
        print("  WARNING: Ollama is NOT running.")
        print("  Run: ollama serve   then:  ollama pull llama3")
    else:
        models = get_available_models()
        print(f"  Ollama OK  ·  Models: {', '.join(models) or 'none pulled yet'}")
    print(sep)
    app.run(debug=True, host="0.0.0.0", port=5001)
