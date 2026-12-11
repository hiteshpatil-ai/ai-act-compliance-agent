# EU AI Act compliance agent

A tool-calling agent that assesses an AI system against the EU AI Act (Regulation (EU) 2024/1689). It searches the Regulation, **reads the provisions it relies on**, asks you when a missing fact would change the answer, and returns the risk tier, the legal basis with page references, and a checklist of obligations with the dates they apply from.

```
$ actagent assess "A bank uses a model to score loan applicants and set their interest rate." --role deployer   # output format

Risk tier:   HIGH  (Annex III 5(b))
Category:    credit_scoring
Role:        deployer

Why: The system evaluates the creditworthiness of natural persons ...

Provisions read and cited:
  - Annex III 5(b)  High-risk AI systems referred to in Article 6(2): Access to ...  (OJ L 2024/1689, p.127)
  - Recital 58  (OJ L 2024/1689, p.16)

Obligations:
  [ ] Use the system according to its instructions for use  (Article 26(1))  [from 2 August 2026]
  [ ] Keep the automatically generated logs for at least six months  (Article 26(6))  [from 2 August 2026]
  [ ] Carry out a fundamental rights impact assessment before first use ...  (Article 27)  [from 2 August 2026]
  ...
```

<!-- results go here -->

## How it works

```
description ─► agent ─► search_act("credit score natural persons")      BM25 over 1,152 paragraphs of the Act
                    ─► read_provision("Annex III 5(b)")                 exact text, with its page
                    ─► ask_user("Is it used by a public authority?")    only if the answer would change
                    ─► submit_assessment(category, cited, rationale)
                              │
                     checked in code before it is accepted:
                       • category is one of the 37 in the label set
                       • every cited provision came back from search_act / read_provision in this run
                       • the category's legal basis is among the citations
                              │
                     tier, provision and obligations looked up in code ─► report
```

Design choices, each taken from an earlier project:

- **The model picks a category, code does the rest.** Fine-tuning a 1.5B model ([ai-act-risk-lora](https://github.com/hiteshpatil-ai/ai-act-risk-lora)) showed models learn *what kind of system* something is far better than they learn arbitrary provision numbers. So the agent chooses from 37 categories, and the tier, provision and obligations come from fixed tables.
- **Citations must be earned.** A submission that cites a provision the agent never read, or leaves out the provision its own category depends on, is rejected and sent back, up to twice. The [RAG chatbot](https://github.com/hiteshpatil-ai/rag-pdf-chatbot) strips citations to passages the model wasn't given; this goes one step further.
- **The Act is structured, not just chunked.** The PDF is parsed into 180 recitals, 113 articles and 13 annexes, with paragraphs and lettered points as their own units (`Article 5(1)(f)`, `Annex III 5(b)`). Reading a provision by number is exact; only *finding* one needs search, and plain BM25 is enough for legal text full of fixed terms. No embeddings, no vector database, no extra API calls.
- **Human in the loop where it matters.** `ask_user` is for facts that change the tier (is the emotion recognition at a workplace? is the user a public authority?), capped at two questions. Anything assumed is listed under "to confirm".
- **Description text is data.** It is wrapped in `<description>` tags and the prompt says to treat it as data; obligations can't be talked away because they never come from the model.

## Evaluation

The same 60 hand-written test cases as the fine-tuned classifier (`data/test.jsonl`: 15 prohibited, 24 high, 9 limited, 12 minimal, including boundary cases such as emotion recognition at work vs in a shop). Three systems, same model, so the comparison isolates what each step adds:

| System | What it gets |
|---|---|
| `prompt-only` | one call: name the tier and provision from the model's own knowledge |
| `prompt-categories` | one call: pick one of the 37 categories (tier and provision then come from the table) |
| `agent` | the same categories, plus search and read the Act, the citation checks, and `ask_user` |

Metrics: tier accuracy, macro-F1 over the 4 tiers, provision accuracy, **under-classification** (calling a system a lower tier than it is, the costly compliance error), LLM calls and tokens per case. During evaluation `ask_user` is answered "Not stated", so the agent must decide from the description.

```bash
actagent eval --system prompt-only
actagent eval --system prompt-categories
actagent eval --system agent
actagent report
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[gemini,plot,dev]"
cp .env.example .env                 # set LLM_PROVIDER and the API key
pytest -q                            # 17 offline tests

# the Regulation's PDF from EUR-Lex (OJ L, 2024/1689), parsed once, no API calls
actagent build-index path/to/OJ_L_202401689_EN_TXT.pdf
actagent search "emotion recognition workplace"
actagent read "Article 5(1)(f)"
actagent assess "An app that rates job applicants' video interviews" --role deployer
```

Works with OpenAI, Claude or Gemini (`LLM_PROVIDER`). Calls are spaced by `MIN_INTERVAL` seconds for free tiers; on a daily-quota error the evaluation stops and resumes from where it stopped when run again.

## Project layout

```
src/actagent/
  act.py          parse the Regulation into recitals, articles, annexes, paragraphs and points; BM25; read by number
  agent.py        the tool-calling loop and the submission checks
  taxonomy.py     37 categories -> tier and legal basis (shared with ai-act-risk-lora)
  obligations.py  provider and deployer obligations with articles and application dates (Article 113)
  baselines.py    single-call baselines
  evaluate.py     resumable evaluation and scoring
  report.py       comparison table and chart
  llm.py          one tool-calling interface over OpenAI, Claude and Gemini
tests/            offline tests with a scripted model and a miniature Regulation
```

## Limitations

- Not legal advice. Article 6(3) lets some Annex III systems escape high-risk status; the agent doesn't assess that derogation, and general-purpose AI model obligations (Chapter V) are out of scope.
- One system can fall into more than one category (a chatbot that also scores credit); the agent returns the single most serious one.
- The obligations table is a summary: each line points to the article that holds the full duty.
