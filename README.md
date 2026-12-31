# Estadodoestado
Insights do parlamento

EstadoDoEstado is a project for exploring the Portuguese parliament with AI, built to practise and show AI engineering skills: RAG, LLM agents and workflows, prompt optimisation, tracing, and evals that run in CI alongside the tests.

**Status:** the first feature works from the command line. There is no website yet.

## What it does now

It downloads a past plenary session, splits it by speaker, and summarises it. Every statement in the summary carries a quote from the transcript. Code checks that the quote is really there. If it isn't, the model gets one chance to copy it correctly, and then the statement is removed. Party positions in votes are read from the official result sentence, never from the model, and the proposal must be the one announced just before that sentence.

```mermaid
flowchart LR
    A[Download pages] --> B[Split by speaker] --> C[Draft summary<br>LLM] --> D[Correct misquotes<br>LLM, only if needed] --> E[Check quotes<br>and votes]
```

| Tool | Its job here |
|---|---|
| [Temporal](https://docs.temporal.io/develop/python) | Runs the five steps, retries failures, and resumes after a crash |
| Gemini, through the OpenAI-compatible API | Writes the draft and corrects its misquotes. The provider is [configuration](src/estadodoestado/llm.py) |
| [MLflow](https://mlflow.org/docs/latest/genai/) | Records every model call, and the eval results |
| Pydantic | Defines the shape of the answer the model must give |

LangGraph and DSPy come next: LangGraph to correct statements that say more than their quotes, and DSPy to tune the prompt against the evals.

## Run it

You need [uv](https://docs.astral.sh/uv/), the [Temporal CLI](https://docs.temporal.io/cli) and a [Gemini API key](https://aistudio.google.com/apikey). The free tier is enough for development. Google's [terms](https://ai.google.dev/gemini-api/terms) require the paid tier for an app offered to users in the EEA.

```sh
uv sync
temporal server start-dev                      # terminal 1, then open http://localhost:8233
GEMINI_API_KEY=... uv run estadodoestado worker    # terminal 2
uv run estadodoestado summarise                # terminal 3
```

This takes the latest session with a published transcript, which is usually a few weeks old. For another one, add its link from [debates.parlamento.pt](https://debates.parlamento.pt/catalogo/r3/dar/01), or the last part of it, such as `17/02/021/2026-11-24`. Downloading takes a few minutes, because the site asks for two seconds between pages. Transcripts and summaries go to `data/`, which stays out of git. Layouts from the 2000s and earlier aren't supported yet.

To see the model calls: `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`

## Tests, evals and traceability

- **Tests** (`uv run pytest`) check the code, with a fake model. They run on every pull request. Each run saves its log to `test.log`, which CI keeps as the `test-log` artifact. To see it live, add `-v --log-cli-level=INFO`.
- **Evals** (`uv run python -m evals.plenary_summary.run`) check the answers of the real model on [short excerpts](evals/plenary_summary/cases), and fail when a score is too low. They run when the prompt, the model code or the evals change.
- **Traceability** (`uv run python -m tools.traceability`): [features.toml](features.toml) lists each feature and its acceptance criteria. CI fails when a feature has no code, or a criterion has no test or eval.

## Planned features

- [Answer questions about parliament with cited sources (RAG)](https://github.com/gleal42/Estadodoestado/issues/1)
- [Compare campaign promises with what was implemented](https://github.com/gleal42/Estadodoestado/issues/2)
- [Show each politician's past stances by topic](https://github.com/gleal42/Estadodoestado/issues/3)
