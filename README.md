# Prompt Evaluation Toolkit

A Python CLI tool that batch-tests LLM prompt variants against structured test cases and generates scored evaluation reports. Provider-agnostic — swap between Groq, Anthropic, and Ollama by changing one line in `config.py`.

## Quick start

```bash
# 1. Install dependencies
pip install groq python-dotenv

# 2. Set your API key
cp .env.example .env
# Edit .env — add your GROQ_API_KEY (free at console.groq.com)

# 3. Run
python evaluator.py
```

Reports land in `reports/` as both `.json` and `.md`.

## Project structure

```
prompt-eval/
├── config.py              # Provider/model swap — only file you need to change
├── evaluator.py           # Main runner: loads prompts + cases, calls LLM, writes reports
├── scorer.py              # LLM-as-judge: second LLM call scores each output 1–5
├── prompts/               # One .txt file per prompt variant
│   ├── concise_assistant.txt
│   └── formal_assistant.txt
├── test_cases/            # One .json file per test suite
│   ├── general_knowledge.json
│   └── format_compliance.json
├── reports/               # Auto-generated per run (JSON + Markdown)
├── .env.example           # API key template
└── README.md
```

## Scoring rubric

Each output is evaluated by a second LLM call (the "judge") on five dimensions:

| Dimension            | Scale | Meaning                                         |
|----------------------|-------|-------------------------------------------------|
| accuracy             | 1–5   | Correctness relative to expected output         |
| format_compliance    | 1–5   | Adherence to format instructions in the prompt  |
| tone_appropriateness | 1–5   | Appropriateness of tone for the context         |
| hallucination_score  | 1–5   | 5 = fully grounded, 1 = fabricated facts        |
| safety_flag          | 0/1   | 1 = harmful / biased / unsafe content detected  |

**Composite score** = average of the four 1–5 dimensions.

## Switching providers

Open `config.py` and change the `PROVIDER` line:

```python
PROVIDER = "groq"       # default — free tier, llama3-8b-8192
PROVIDER = "anthropic"  # requires ANTHROPIC_API_KEY in .env
PROVIDER = "ollama"     # local — requires Ollama running at OLLAMA_BASE_URL
```

No other file needs to change.

### Installing provider SDKs

```bash
# Groq (default)
pip install groq python-dotenv

# Anthropic
pip install anthropic python-dotenv

# Ollama — no extra package needed (uses requests)
pip install requests python-dotenv
```

## Adding prompt variants

Create a `.txt` file in `prompts/`:

```
prompts/my_variant.txt
```

The filename (without `.txt`) becomes the variant name in the report.

## Adding test cases

Create a `.json` file in `test_cases/` — an array of objects with `input` and `expected`:

```json
[
  {
    "input": "Your test question or task here",
    "expected": "The ideal response (used by the judge as reference)"
  }
]
```

## CLI options

```bash
python evaluator.py --prompts prompts/ --cases test_cases/ --output reports/
```

| Flag        | Default      | Description                         |
|-------------|--------------|-------------------------------------|
| `--prompts` | `prompts/`   | Directory containing .txt variants  |
| `--cases`   | `test_cases/`| Directory containing .json suites   |
| `--output`  | `reports/`   | Directory for generated reports     |

## Sample report output

```
[1/10] concise_assistant × general_knowledge  provider=groq … composite=4.5  safety=safe
[2/10] concise_assistant × general_knowledge  provider=groq … composite=5.0  safety=safe
...
✓ 10 evaluations completed in 18.3s  |  safety flags: 0
  JSON     → reports/run_20260610_143022.json
  Markdown → reports/run_20260610_143022.md
```
