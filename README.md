# LLM Research Assistant — powered by Ollama

An interactive Flask web app to explore LLM project interview Q&A,
with a live chat assistant running entirely locally via Ollama.

---

## Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com) installed on your machine

---

## Quick Start

### 1. Install Ollama and pull a model

```bash
# Install Ollama from https://ollama.com/download
# Then pull a model (llama3 recommended):
ollama pull llama3
```

### 2. Start Ollama

```bash
ollama serve
```

### 3. Set up the Python environment

```bash
cd llm_research_assistant
python -m venv venv

# Windows:
venv\Scripts\activate
# macOS/Linux:
source venv/bin/activate

pip install -r requirements.txt
```

### 4. Run the app

```bash
python app.py
```

Open your browser at **http://127.0.0.1:5000**

---

## Run in VS Code

1. Open the `llm_research_assistant` folder in VS Code
2. Install the **Python** extension if not already installed
3. Select the `venv` interpreter (`Ctrl+Shift+P` → "Python: Select Interpreter")
4. Press **F5** to launch with the included `.vscode/launch.json` config

---

## Changing the model

Edit `app.py` line 8:

```python
OLLAMA_MODEL = "llama3"   # change to: mistral, phi3, gemma2, etc.
```

Any model you have pulled with `ollama pull <name>` will work.

---

## Features

- 📋 **Q&A Cards** — expandable interview questions with answers and tags
- ✦ **Deepen with Ollama** — per-card AI deep-dive using your local model
- 💬 **Streaming Chat** — real-time token-by-token responses via SSE
- 🟢 **Status Indicator** — live Ollama health check in the header

---

## Project Structure

```
llm_research_assistant/
├── app.py                  # Flask routes + Ollama integration
├── requirements.txt        # Python dependencies
├── README.md
├── .vscode/
│   └── launch.json         # VS Code debug config
└── templates/
    └── index.html          # Single-page UI
```
