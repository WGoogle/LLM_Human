# Insurance AI Reply Edit Score

A small reference implementation for measuring how much a human reviewer changes
an AI-generated insurance reply.

The main output is an **AI draft retention score from 0 to 100**:

| Score | Interpretation |
|---:|---|
| 95–100 | Accepted as-is or cosmetic edits only |
| 80–94.9 | Light edit |
| 60–79.9 | Meaningful edit |
| 40–59.9 | Major edit |
| 0–39.9 | Rewrite or critical fix |

`reviewer_effort` is reported as `100 - score`. This is an edit magnitude proxy,
not elapsed editing time and not a verdict on whether the AI or reviewer was right.

## The consolidated metric

There are exactly two scoring modes.

### Deterministic mode

This local, multi-layer pipeline combines:

1. **Surface preservation (45%)** — token-level edit similarity after ignoring case,
   punctuation, whitespace, Unicode variants, and currency comma formatting.
2. **Semantic preservation (55%)** — local `all-mpnet-base-v2` embeddings with
   bidirectional sentence/claim alignment. This captures synonyms and reordering
   while penalizing material additions and removals.
3. **Critical-change guardrails** — deterministic extraction of money, percentages,
   dates/deadlines, case or policy IDs, negations, and obligation words. These apply
   small penalties plus score caps. NLI adds contradiction and factual-correction
   caps in deterministic mode; the judge supplies those caps in AI mode.
4. **Local NLI** — `cross-encoder/nli-deberta-v3-base` compares aligned claims in
   both directions and grounds claims against supplied case/policy context. It detects
   contradictions and factual corrections without calling a generative model.

The deterministic path also includes a small auditable insurance layer:

- approved equivalences for proof of loss/POL, ACV, ALE, OEM, and EOB;
- direct person and organization comparison against approved context;
- coverage/applicability polarity checks such as `applies` versus `does not apply`;
- consent, appeal/review rights, repair-shop choice, data minimization, and
  represented-party compliance concepts;
- context-grounded unmatched-claim detection for required content added or removed;
- polite-request handling so `could you please` is not treated as weaker permission.

### AI mode

This path sends the two texts and approved context to one structured LLM Gateway
judge. The judge supplies semantic preservation, change classification, evidence,
and factual/contradiction/compliance flags. Deterministic critical-field checks remain
as safety guardrails, but MPNet and NLI are not run in this mode.

The uncapped formula is:

```text
score = 0.45 × surface_preservation + 0.55 × semantic_preservation
        − min(20, 4 × number_of_changed_critical_categories)
```

Then the strictest applicable cap is used:

| Change | Maximum score |
|---|---:|
| Contradiction | 40 |
| Compliance meaning changed | 50 |
| Factual correction | 55 |
| Negation or obligation changed | 60 |
| Material content added/removed | 65 |
| Amount, percentage, or deadline changed | 70 |

Exact or cosmetically equivalent text returns 100 without loading MPNet/NLI or
calling an LLM.

### Why the other proposed algorithms were removed

- Character diff duplicates token edit distance and over-penalizes formatting.
- BERTScore and BLEURT overlap with MPNet semantic preservation and can
  miss a single changed number or negation.
- Hand-maintained synonym/phrase clusters overlap with semantic comparison and add
  insurance-specific maintenance burden.
- Paragraph, sentence, clause, and token scores create correlated signals that are
  difficult to explain or calibrate. Sentence/claim units are used for alignment,
  but are not added as separate weighted metrics.
- Bidirectional AI judging doubles latency and cost. It is better kept as an offline
  bias audit on a validation sample rather than included in every production score.

## Setup

Python 3.10 or newer is required. Sentence Transformers and its PyTorch dependencies
are installed with the project. The first deterministic run downloads and caches the
MPNet embedding model and DeBERTa NLI model from Hugging Face.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cp .env.example .env
```

Export the values from `.env` in your shell (the program deliberately does not load
secret files itself):

```bash
export LLM_GATEWAY_API_KEY="your-key"
export LLM_GATEWAY_BASE_URL="https://api.llmgateway.io/v1"
export LLM_GATEWAY_MODEL="openai/gpt-4o-mini"
```

You need an LLM Gateway API key. If your company already operates an
OpenAI-compatible gateway, use its base URL, key, and model identifier instead.
Changing `LLM_GATEWAY_MODEL` switches models without a code change. Confirm the
exact allowed model ID in your gateway account; providers and access vary.

Run the included insurance example:

```bash
insurance-edit-score examples/original.txt examples/reviewed.txt \
  --context examples/context.txt --mode deterministic
```

Or run directly from the checkout without installing:

```bash
PYTHONPATH=src python -m insurance_edit_score.cli \
  examples/original.txt examples/reviewed.txt \
  --context examples/context.txt --mode deterministic
```

Run the AI model path after exporting the gateway settings:

```bash
insurance-edit-score examples/original.txt examples/reviewed.txt \
  --context examples/context.txt --mode ai
```

There are no independent lexical, MPNet-only, NLI-only, or hybrid CLI modes.

Python usage:

```python
from insurance_edit_score import score_edit

result = score_edit(
    ai_reply,
    human_reply,
    policy_and_case_facts,
    mode="deterministic",  # or "ai"
)
print(result["score"], result["band"])
```

## Data, privacy, and production use

Insurance replies may contain personal or regulated data. Before sending them to a
gateway, verify the organization's data-processing agreement, retention settings,
model-provider routing, regional requirements, access controls, and logging policy.
Prefer redacted identifiers when the exact value is not required for comparison.
Never place policy text or customer data in environment variables or logs.
MPNet inference runs locally and does not send reply text to Hugging Face; network
access is only needed to download the model files initially.

The model is not a source of policy truth. Pass only the relevant, approved case and
policy facts through `context`; without context, the judge is instructed not to say
which version is correct. A score should support quality measurement, not automate
coverage decisions or employee performance decisions by itself.

## Calibration before rollout

The weights and bands are sensible starting points, not validated insurance
thresholds. Calibrate them with reviewed historical pairs:

1. Sample at least 200–500 replies across products, channels, reviewers, and case
   complexity. Remove or protect personal data according to your controls.
2. Have two insurance subject-matter reviewers independently label edit effort
   (`none/light/meaningful/major/rewrite`) and critical-change types. Adjudicate a
   shared gold set and record agreement.
3. Freeze a test split. Tune weights and caps only on the remaining calibration set;
   evaluate band accuracy, rank correlation with human effort, critical-change
   recall, latency, and cost on the held-out split.
4. Run the judge with A/B order reversed on a sample. Material score drift signals
   order bias. Also compare candidate gateway models on the same frozen set before
   changing `LLM_GATEWAY_MODEL`.
5. Monitor scores by product and language, manually review low-confidence or
   critical cases, version the prompt/model/scoring policy, and recalibrate after
   policy or model changes.

Synthetic and historical evaluation datasets are intentionally excluded from this
repository. Keep evaluation data in an approved, access-controlled location and do
not commit customer correspondence. The unit tests use only small inline fixtures
for algorithm regression checks.

## Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Tests do not make external requests or require an API key.
