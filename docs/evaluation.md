# RAG evaluation and reliability

The evaluation runner builds on the Phase 4 synthetic retrieval corpus and
metrics. The Phase 5 evaluation exercises `AnswerGenerationService`,
`EvidenceContextBuilder`, prompt rendering, structured generation, and
server-side citation validation. Retrieval itself is the existing
`SearchService`; its implementation and ranking behavior are not changed here.

## Dataset and annotation method

`evaluation/datasets/phase5_rag_v1.json` is versioned as
`evident-phase5-rag-v1`. It contains 14 manually authored question cases:
answerable single- and multi-passage questions, incomplete-evidence and
unsupported-claim traps, one explicit contradiction case, and a no-evidence
case. Each case records expected relevant stable chunk IDs, expected abstention,
a reference answer, grading points, rationale, and deterministic mock output.

The main evidence comes from the nine chunks in the Phase 4 synthetic PDF
snapshot. Two clearly labeled evaluation-only passages add a controlled
15-vs-60-minute conflict; they are not claims about the application or the PDF
corpus. The labels were reviewed manually against the complete passages by one
author. They are first-pass judgments, not independently adjudicated or
customer-data results.

## Metrics and denominators

| Metric | Definition and denominator | Kind / missing-data handling |
| --- | --- | --- |
| Answer relevance | Mean human score from 0 to 3 across responses with a supplied score. | Human only; unjudged responses are excluded; no scores means N/A. |
| Faithfulness | Human-supported factual claims divided by all human-reviewed factual claims. | Human only; zero reviewed claims means N/A. This is not inferred from citation validity. |
| Unsupported claim rate | Human-judged unsupported factual claims divided by all human-reviewed factual claims. | Human only; zero reviewed claims means N/A. |
| Evidence recall | Per-case intersection of expected relevant chunk IDs and assembled, model-visible context IDs divided by that case's expected relevant IDs; macro-average cases with at least one expected ID. | Automated against dataset labels; no expected IDs means that case is excluded; retrieval failures have zero context recall when expected IDs exist. |
| Citation validity | Citation-bearing successful answers that pass the server validator divided by answers with a citation-validation outcome. Validation failures, including a missing-citation failure for a non-abstaining answer, count invalid. | Automated structural/provenance check; no-citation abstentions are N/A. |
| Citation precision | Validated cited chunk IDs that are manually expected relevant IDs divided by all validated cited chunk IDs. | Automated against dataset labels; no citations means N/A. |
| Citation coverage | Expected relevant chunk IDs present among validated citations divided by all expected relevant chunk IDs across answerable cases (micro aggregate). | Automated against dataset labels; missing citations count zero; expected-abstention cases are excluded. |
| Correct abstention rate | Expected-abstention cases with an explicit predicted abstention divided by all expected-abstention cases. | Automated against dataset labels; failed requests are not correct abstentions. |
| False abstention rate | Answerable cases with an explicit predicted abstention divided by all answerable cases. | Automated against dataset labels. |
| Unsupported-answer rate proxy | Answerable, non-abstaining outputs with no citation to any expected supporting chunk divided by answerable, non-abstaining outputs. | Automated proxy only; it is not claim-level support or human faithfulness. |
| Retrieval / generation / total latency | Mean, p50, and p95 in milliseconds over available stage/request samples. p50 and p95 use nearest-rank percentiles. | Measured; missing stages are excluded and sample counts are included. Total time is recorded for failed requests too. |
| Input / output token usage | Sum of provider-reported input/output token counts over responses that expose those counts. | Provider metadata only; missing counts remain null and are never estimated. |

Human output judgments are optional. A judgment file has this shape:

```json
{
  "dataset_id": "evident-phase5-rag-v1",
  "judgments": [
    {
      "case_id": "ingestion-lifecycle",
      "answer_relevance_score": 3,
      "supported_claim_count": 3,
      "unsupported_claim_count": 0
    }
  ]
}
```

Scores use the dataset's 0–3 relevance scale. Claim counts must be supplied
together. The repository does not contain output judgments, so these metrics
remain N/A until an evaluator reviews generated answers.

## Run a deterministic mocked evaluation

From the repository root, run:

```powershell
.\backend\.venv\Scripts\python.exe -m evaluation.phase5_rag --mock
```

The runner writes JSON and Markdown summary files under
`evaluation/results/` (ignored by Git). Use `--output <path>.json` to select
another output path; the `.md` summary uses the same base name. `--mock` uses
the expected evidence IDs as deterministic retrieval results and reference
answers as fake structured outputs. It exercises orchestration, context
assembly, citation validation, reporting, and abstention plumbing; it is **not**
a retrieval or generation quality benchmark. Its automated scores must not be
presented as measured model performance or improvements.
Mocked answers and evidence are deterministic; timestamps and measured
latencies vary between runs.

By default, reports omit answer text, prompts, document passages, and secrets.
For local human review only, `--include-answer-text` adds generated answer text
to the JSON report; protect that report as potentially sensitive.

## Opt-in real Gemini evaluation

The real runner seeds the synthetic corpus and the two conflict fixtures into
the configured PostgreSQL database, creates embeddings, then invokes the
existing `SearchService` and Gemini-backed answer service sequentially. Run
migrations first and use a local/development/test database only. Set
`GEMINI_API_KEY` in the environment or local `.env`, then explicitly opt in:

```powershell
.\backend\.venv\Scripts\python.exe -m evaluation.phase5_rag `
  --real-gemini `
  --output evaluation\results\phase5_rag_real_v1.json
```

The runner rejects a missing key before database setup and refuses a production
environment. Temporary workspace records are deleted in normal cleanup; an
abrupt process termination can leave temporary records behind. This performs
real paid/provider requests and requires a working local PostgreSQL setup and
the configured embedding/reranker model weights. It is not run by the normal
test suite.

## Reliability and limitations

- The Gemini generation path has no automatic retries. Timeouts, quota/rate
  limits, invalid structured output, and citation-validation failures are
  categorized and reported safely; do not retry requests blindly because each
  generation can incur cost and latency. Existing Celery ingestion/embedding
  retries are separate from RAG generation.
- Successful Ask responses include model and prompt versions, retrieval mode,
  retrieval/generation/total latency, and token counts only when the Gemini
  response supplies usage metadata. Safe API logs include outcome category and
  operational metadata, not prompts, answers, or passages.
- Exact evidence-ID and quotation checks establish provenance, not semantic
  entailment or overall answer correctness. Automated metrics are not a
  substitute for human review.
- The corpus is small and synthetic, the labels have one annotator, and the
  mock path injects expected evidence and reference-style output. Real-model
  measurements are run-dependent and should not be generalized from this set.
- The Ask API has no caller authentication or workspace authorization and is
  only enabled in local/development environments. Workspace filtering is not
  authorization. Do not expose it publicly or treat it as production-secure.
