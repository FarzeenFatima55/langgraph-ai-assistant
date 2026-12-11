# LangGraph AI Assistant

A command-line AI assistant built with LangGraph. It takes a question, processes it through a two-node workflow and answers using an LLM (Google Gemini or Groq).

## Workflow

`START → process_question → generate_response → END`

- **State** (`TypedDict`): `question`, `prompt`, `response`
- **process_question**: cleans the input and builds the prompt
- **generate_response**: sends the prompt to the LLM and stores the answer

## Files

| File | Purpose |
| --- | --- |
| `assistant.py` | Google Gemini version |
| `requirements.txt` | Packages for Gemini |
| `.env.example` | Sample environment file |

## Setup

Gemini:

```bash
pip install -r requirements.txt
```

Create a `.env` file containing `GOOGLE_API_KEY=your_key`, then run:

```bash
python assistant.py
```

Groq:

```bash
pip install -r requirements_groq.txt
```

Add `GROQ_API_KEY=your_key` to `.env`, then run:

```bash
python assistant_groq.py
```

Type `exit` to quit.
