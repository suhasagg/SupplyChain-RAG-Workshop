# Module 5: RAG Evaluation

> **Execution modes.** The default experiments are offline, use TF-IDF and truncated SVD rather than OpenAI embeddings, and produce extractive answers from fictional records. `--live` enables paid provider-backed examples when optional dependencies and credentials are installed. Offline scores are not evidence of live semantic quality. All source and query IDs refer to the synthetic corpus.


## Introduction
A plausible logistics answer is not enough. We must know whether retrieval found required historical records, whether the answer uses those records faithfully, whether it answers the question completely and whether unsupported questions abstain. This module uses 15 labeled development queries over 20 fictional records. Ten questions have one labeled record; five require two. The labels are intentionally inspectable, not statistically representative of a real enterprise corpus.

## Why Evaluation Matters
### The Challenge
RAG failures have multiple causes: a missing source, a misleading rank, a context budget that drops evidence, a generator that invents an action, an irrelevant but technically grounded response, or an unsafe recommendation. A single answer rating hides where to fix the pipeline. For a cold-chain question, a retrieval miss and a false release claim require different remedies.
### Without Evaluation
A developer may inspect a handful of fluent answers and assume success. Increasing k may make answers longer without improving relevance. A model judge may score an answer high despite missing a required source. A passing synthetic benchmark may conceal unsupported real-world questions.
### With Evaluation
Freeze a dataset, record actual source IDs and answers, compute retrieval metrics and separate generation scores, compare configurations and inspect failures. Add hard negatives, adversarial queries and holdout labels. Use regression thresholds to prevent known behavior from degrading, not to claim full production certification.

## Two-Layer Evaluation Approach
### Why Two Layers?
Layer 1 assesses retrieved evidence relative to labels. Layer 2 assesses the generated answer relative to evidence and user need. If retrieval recall is low, improve indexing/routing before prompt engineering. If recall is high but answer completeness is low, inspect context formatting, truncation and generation. If both are high but a response includes irrelevant actions, add relevance and abstention metrics.

## Layer 1: Retrieval Evaluation
### Creating Ground Truth
Each query contains `query_id`, `question`, `relevant_record_ids`, `category`, `reference_answer` and `expected_facts`. Human annotators should identify all required sources independently of the retriever, document relevance criteria, reconcile disagreements and freeze versions. Multi-source questions must label both records. Keep hard negatives separate because recall is undefined for an empty relevant set; score correct abstention explicitly. The workshop reports macro averages over positive queries.
### Precision@K
Precision = relevant unique IDs returned in top k / k. The denominator is requested slots even when fewer records are returned, a deliberate convention in this workshop. It penalizes empty slots and allows fair comparisons at fixed k. If a query has one relevant record and returns three including that record, precision is 1/3. Alternative conventions use the number returned; state the choice. Duplicate chunks from one record count once.
### Recall@K
Recall = relevant IDs found / number of labeled relevant IDs. For a two-record question where k=1, maximum recall is 0.5. If all labels are returned, recall is 1 even when extra documents appear. Recall is not the fraction of all corpus records retrieved.
### F1 Score
F1 = 2PR/(P+R) if P+R is positive, else zero. Compute per query and macro-average. The harmonic mean of macro precision and macro recall generally differs from mean per-query F1. For retrieved [LOG-001, LOG-002, LOG-003] and labels [LOG-001, LOG-002], precision 2/3, recall 1, F1 0.8. MRR is reciprocal rank of first relevant record averaged across queries; it does not measure all-source coverage. Hit rate indicates at least one label found.
### Complete Retrieval Metrics Function
```python
from workshop import metrics
assert abs(metrics(['LOG-001','LOG-002','LOG-003'],['LOG-001','LOG-002'],3)['f1']-.8)<1e-9
```
`metrics()` deduplicates IDs before truncating to k. The evaluation uses unique parents; live chunk results may deduplicate to fewer than k parents. For a production passage benchmark use passage-level labels in addition to source labels. Do not mix them within one metric.

## Layer 2: Generation Evaluation
### The Challenge
An answer can cite a correct source and still misunderstand it. For LOG-019, product temperature remained within specification, so claiming an excursion is a contradiction. A response can be grounded in the wrong retrieved source and therefore irrelevant. An answer can omit a key action or include unsupported authorization. Exact string matching detects only a subset of these problems.
### Using LLM-as-Judge
Use an independent model with a clear rubric, answer, question, actual context and reference. Return structured scores with rationales. Validate schema and ranges, log judge model/version and prompt version, and sample human reviews. Separate answer-model and judge calls in cost accounting. A judge can be biased toward verbose answers or its own style, so calibrate against human labels and repeat if needed. The live `judge()` function requires credentials and returns groundedness, completeness and relevance in [0,1]. These scores were not run in the packaged offline results.
### Groundedness (Faithfulness)
Measure whether claims are supported by actual provided evidence. Segment the answer into factual claims, check each against context and flag contradictions. A correct fact from external knowledge can be ungrounded if absent from context. The offline metric named `extractive_groundedness` only checks that returned resolution spans occur in the extractive answer; by construction it is easy to pass. It must not be described as an LLM hallucination benchmark.
### Completeness
Measure coverage of required answer facts, not length. Reference actions for multi-source questions contain required controls from each labeled record. `exact_fact_coverage` checks substring presence of selected reference action phrases; it can miss paraphrases and cannot evaluate whether other text contradicts them. Live semantic completeness uses the reference and question; a reference can itself be incomplete, so adjudicate disagreements with humans.
### Relevance
Does the response answer the user question without extraneous actions? The offline baseline often includes three resolutions even when only one is relevant. Its high exact coverage and citation validity do not imply relevance. A judge or human should penalize irrelevant text, and retrieval precision is an upstream warning signal. For unsupported requests the relevant answer is an explicit abstention, not a generic list of controls.
### Combining Metrics
Report each metric separately. An aggregate score can be used for ranking experiments only after specifying weights and mandatory safety gates. High retrieval recall cannot compensate for a false claim that authorizes shipment release. For negative queries report abstention accuracy, false-answer rate and false-abstention rate on valid positives. Do not average these with positive recall as if they share a denominator.

## Production Targets
### Recommended Thresholds
Illustrative gates for a development benchmark: recall at least .90, citation validity 1.00, exact-fact coverage at least .90; block below .70 recall or any invalid citation. The workshop's `release_gate()` is intentionally an offline regression gate, not production readiness. A production gate also needs held-out relevance, semantic faithfulness, security and privacy checks, no unsupported authorization, agreed latency/cost SLOs and failure handling.
### Failure Pattern Playbook
| Symptom | Likely layer | Diagnostic | Corrective action |
|---|---|---|---|
| Required ID absent | Retrieval | Inspect label, rank, filters | Tune chunking, hybrid, k or rewrite |
| ID present but fact absent | Context | Inspect actual passage/prompt | Parent expansion or better chunk selection |
| Fact in context but omitted | Generation | Compare response to reference | Prompt/synthesis change |
| Cited claim unsupported | Validation | Inspect claim/source pair | Block or correct; improve grounding |
| Correct but irrelevant answer | Retrieval/generation | Check precision and answer relevance | Rerank, scope, selective synthesis |
| Unsupported question answered | Scope/abstention | Inspect hard-negative score | Scope gate, evidence sufficiency |
| High latency | System | Separate retrieval, generation, judge | Cache, reduce k, bound concurrency |

## A/B Testing Different Configurations
### Setup
Freeze corpus, labels, embedding model, parser and evaluation convention. Change one variable (k, retrieval method, threshold, chunk size) at a time. For stochastic models run repetitions with the same inputs and track variance. Compare paired per-query differences; aggregate gains can hide a regression in critical categories. Do not tune and report the same set as an independent test.
### Example Comparison
```python
from workshop import Search,evaluate
s=Search()
for k in (1,3,5,7):
    e=evaluate(s,k,'vector')
    print(k,e['means']['precision'],e['means']['recall'],e['means']['f1'])
```
The saved report includes 16 method/k combinations. Larger k improves multi-source coverage up to saturation but reduces precision and increases context. Select based on intended task, not just the highest F1. For a single exact lookup, k=1 may be sufficient; for multi-source synthesis, more sources are needed.
### Release Gate
```python
from workshop import release_gate,evaluate
print(release_gate(evaluate(k=3)['means']))
```
A gate is an explicit decision policy. `PASS (offline regression only)` must not be shown as proof of production safety. A false answer on a hard negative remains a known issue even if positive-query gate passes. Add a hard-negative gate and require human review for high-impact use.

## Automated Evaluation Pipeline
CI loads the immutable corpus, runs unit tests and offline benchmarks, stores JSON results and checks thresholds. Live evaluations run only in an approved environment with a budget and secrets; never require paid API access for every contribution. Record failed, timed-out and skipped rows separately. If a dependency changes, rebuild and evaluate before release. A baseline report should include configuration, dataset fingerprint and timestamp, plus all row-level outputs.

## Human Evaluation
### Annotation Guidelines
Annotators receive the question, authorized evidence and response. Mark source relevance, each supported or unsupported claim, missing required facts, irrelevant content, correct abstention and unsafe action requests. Use a shared rubric with examples. Ask a second reviewer to adjudicate customs or quality-related ambiguities. Avoid using the model's own generated answer as the only ground truth.
### Inter-Rater Agreement
Cohen's kappa = (observed agreement − expected chance agreement)/(1−expected agreement). For 10 items, if raters agree on 8, raw agreement is .8; kappa depends on their marginal label frequencies. High raw agreement can reflect class imbalance. Use kappa for categorical judgments and consider weighted kappa for ordinal labels. Report sample size and disagreements; do not fabricate annotation results when only one synthetic author exists.

## Continuous Evaluation
### Monitoring Dashboard
Track recall and precision on periodic labeled samples, source freshness, abstention rate, invalid citation rate, unsupported claims, tool errors, p50/p95 latency and provider usage. Segment by category, hub, language and query type. Store only necessary redacted inputs. Compare distributions against baseline and inspect outliers.
### Alerts
Alert on sustained change, not isolated expected noise. Block when authorization or citation validation fails. For quality drift, route examples to annotation, investigate source version changes and roll back if needed. Monitor hard-negative behavior separately because a high positive recall can coexist with poor abstention.

## Best Practices
### 1. Start Small
Begin with a small labeled set and deterministic regression, then expand with real authorized questions and adversarial cases. Make labels and expected actions reviewable.
### 2. Balanced Dataset
Cover single/multi-source, exact ID, category filters, paraphrases, typos, dates, out-of-scope and in-scope-but-unanswerable queries. Include high-priority cases and overlapping vocabulary. Avoid measuring only obvious title matches.
### 3. Multiple Annotators
Use independent labels and adjudication for ambiguous relevance. Track label versions. Evaluate judge agreement with humans before relying on it for gates.
### 4. Iterate
Diagnose failures, change one variable, rerun unchanged labels and verify on holdout. Add newly discovered failures to regression, but preserve a separate evaluation set. Measure cost/latency as well as quality.

## Common Pitfalls
### 1. No Ground Truth
Without explicit labels, retrieval quality is anecdotal. A model cannot reliably label its own retrieval performance without independent evidence.
### 2. Overfitting to Eval Set
The 15 questions are development fixtures. Optimizing aliases and parameters on them can inflate metrics. Create a holdout with different wording and source combinations.
### 3. Only Testing Generation
A prompt change cannot recover missing evidence. Evaluate retrieval independently, including exact IDs and multi-source recall.
### 4. Trusting LLM-as-Judge Blindly
Judges can hallucinate, prefer verbose text and miss contradictions. Validate schema, calibrate with humans and log model version. Do not substitute a judge for critical safety validation.

## Tools and Frameworks
### RAGAS
RAGAS provides metrics for retrieval/context and answer faithfulness and relevance; APIs and metric names vary by version. It often requires an LLM or embeddings and costs money to run. Adapt the dataset fields carefully and inspect metric definitions before comparing with the workshop's exact-span proxies. It is an extension, not a dependency of the offline benchmark.
### LangChain Evaluation
Use a LangChain model and prompt/parser for custom judge rubrics, as `live.judge()` demonstrates. LangSmith or other experiment trackers can store runs, dataset versions and feedback; this workshop stores results locally. Do not claim a hosted experiment was run unless it was actually executed.

## References
- Information retrieval evaluation: https://nlp.stanford.edu/IR-book/
- RAGAS: https://docs.ragas.io/
- LangChain: https://python.langchain.com/docs/

## Conclusion
Measure retrieval, generation, abstention and safety separately. The positive development set demonstrates basic source coverage, not generalization. The benchmark's precision limitation and unsupported fuel-surcharge answer are important examples of remaining work.
## Configuration grid — observed local results

|Method|k|Precision|Recall|F1|MRR|Exact fact coverage|Mean context words|
|---|---|---|---|---|---|---|---|
|vector|1|1.000|0.833|0.889|1.000|0.833|78.5|
|vector|3|0.444|1.000|0.600|1.000|1.000|169.3|
|vector|5|0.267|1.000|0.413|1.000|1.000|174.1|
|vector|7|0.190|1.000|0.315|1.000|1.000|174.1|
|hybrid|1|1.000|0.833|0.889|1.000|0.833|78.5|
|hybrid|3|0.444|1.000|0.600|1.000|1.000|231.3|
|hybrid|5|0.267|1.000|0.413|1.000|1.000|350.6|
|hybrid|7|0.190|1.000|0.315|1.000|1.000|452.9|
|keyword|1|1.000|0.833|0.889|1.000|0.833|78.5|
|keyword|3|0.444|1.000|0.600|1.000|1.000|234.7|
|keyword|5|0.267|1.000|0.413|1.000|1.000|351.5|
|keyword|7|0.190|1.000|0.315|1.000|1.000|455.7|
|latent|1|1.000|0.833|0.889|1.000|0.833|78.5|
|latent|3|0.444|1.000|0.600|1.000|1.000|231.5|
|latent|5|0.267|1.000|0.413|1.000|1.000|387.2|
|latent|7|0.190|1.000|0.315|1.000|1.000|525.1|


### Q01 — What should planning do when a container misses its ocean vessel cutoff?

Expected: `LOG-001`. Reference: Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning.

|Method/k|Returned sources|Precision|Recall|F1|Fact coverage|
|---|---|---|---|---|---|
|vector:1|LOG-001|1.000|1.000|1.000|1.000|
|vector:3|LOG-001|0.333|1.000|0.500|1.000|
|vector:5|LOG-001|0.200|1.000|0.333|1.000|
|vector:7|LOG-001|0.143|1.000|0.250|1.000|
|hybrid:1|LOG-001|1.000|1.000|1.000|1.000|
|hybrid:3|LOG-001, LOG-008, LOG-004|0.333|1.000|0.500|1.000|
|hybrid:5|LOG-001, LOG-008, LOG-004, LOG-002, LOG-014|0.200|1.000|0.333|1.000|
|hybrid:7|LOG-001, LOG-008, LOG-004, LOG-002, LOG-014, LOG-007, LOG-013|0.143|1.000|0.250|1.000|
|keyword:1|LOG-001|1.000|1.000|1.000|1.000|
|keyword:3|LOG-001, LOG-002, LOG-004|0.333|1.000|0.500|1.000|
|keyword:5|LOG-001, LOG-002, LOG-004, LOG-008, LOG-014|0.200|1.000|0.333|1.000|
|keyword:7|LOG-001, LOG-002, LOG-004, LOG-008, LOG-014, LOG-007, LOG-013|0.143|1.000|0.250|1.000|
|latent:1|LOG-001|1.000|1.000|1.000|1.000|
|latent:3|LOG-001, LOG-014, LOG-008|0.333|1.000|0.500|1.000|
|latent:5|LOG-001, LOG-014, LOG-008, LOG-004, LOG-011|0.200|1.000|0.333|1.000|
|latent:7|LOG-001, LOG-014, LOG-008, LOG-004, LOG-011, LOG-020, LOG-013|0.143|1.000|0.250|1.000|

Baseline answer:

```text
Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning. [LOG-001]
```

The query requires one primary record. Inspect whether k>1 adds unrelated resolutions. A relevance-aware generator should retain only supported facts responsive to the question.

### Q02 — A refrigerated food shipment went above the temperature limit and its door was open; what next?

Expected: `LOG-002`. Reference: Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.

|Method/k|Returned sources|Precision|Recall|F1|Fact coverage|
|---|---|---|---|---|---|
|vector:1|LOG-002|1.000|1.000|1.000|1.000|
|vector:3|LOG-002, LOG-011, LOG-019|0.333|1.000|0.500|1.000|
|vector:5|LOG-002, LOG-011, LOG-019, LOG-015|0.200|1.000|0.333|1.000|
|vector:7|LOG-002, LOG-011, LOG-019, LOG-015|0.143|1.000|0.250|1.000|
|hybrid:1|LOG-002|1.000|1.000|1.000|1.000|
|hybrid:3|LOG-002, LOG-011, LOG-015|0.333|1.000|0.500|1.000|
|hybrid:5|LOG-002, LOG-011, LOG-015, LOG-019, LOG-001|0.200|1.000|0.333|1.000|
|hybrid:7|LOG-002, LOG-011, LOG-015, LOG-019, LOG-001, LOG-004, LOG-006|0.143|1.000|0.250|1.000|
|keyword:1|LOG-002|1.000|1.000|1.000|1.000|
|keyword:3|LOG-002, LOG-011, LOG-015|0.333|1.000|0.500|1.000|
|keyword:5|LOG-002, LOG-011, LOG-015, LOG-019, LOG-001|0.200|1.000|0.333|1.000|
|keyword:7|LOG-002, LOG-011, LOG-015, LOG-019, LOG-001, LOG-004, LOG-007|0.143|1.000|0.250|1.000|
|latent:1|LOG-002|1.000|1.000|1.000|1.000|
|latent:3|LOG-002, LOG-011, LOG-019|0.333|1.000|0.500|1.000|
|latent:5|LOG-002, LOG-011, LOG-019, LOG-015, LOG-008|0.200|1.000|0.333|1.000|
|latent:7|LOG-002, LOG-011, LOG-019, LOG-015, LOG-008, LOG-014, LOG-005|0.143|1.000|0.250|1.000|

Baseline answer:

```text
Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff. [LOG-002]
Reconnect approved shore power; quarantine if logger exceeds specification and assign a signed power handover checklist. [LOG-011]
Move cartons to controlled staging; request quality inspection and validate humidity-resistant packaging. [LOG-019]
```

The query requires one primary record. Inspect whether k>1 adds unrelated resolutions. A relevance-aware generator should retain only supported facts responsive to the question.

### Q03 — How do we resolve a physical count discrepancy from queued mobile picks?

Expected: `LOG-003`. Reference: Reconcile queued scans; recount the bin with two operators and post an approved inventory adjustment.

|Method/k|Returned sources|Precision|Recall|F1|Fact coverage|
|---|---|---|---|---|---|
|vector:1|LOG-003|1.000|1.000|1.000|1.000|
|vector:3|LOG-003, LOG-018, LOG-017|0.333|1.000|0.500|1.000|
|vector:5|LOG-003, LOG-018, LOG-017|0.200|1.000|0.333|1.000|
|vector:7|LOG-003, LOG-018, LOG-017|0.143|1.000|0.250|1.000|
|hybrid:1|LOG-003|1.000|1.000|1.000|1.000|
|hybrid:3|LOG-003, LOG-017, LOG-018|0.333|1.000|0.500|1.000|
|hybrid:5|LOG-003, LOG-017, LOG-018, LOG-012, LOG-006|0.200|1.000|0.333|1.000|
|hybrid:7|LOG-003, LOG-017, LOG-018, LOG-012, LOG-006, LOG-009, LOG-020|0.143|1.000|0.250|1.000|
|keyword:1|LOG-003|1.000|1.000|1.000|1.000|
|keyword:3|LOG-003, LOG-017, LOG-018|0.333|1.000|0.500|1.000|
|keyword:5|LOG-003, LOG-017, LOG-018, LOG-006, LOG-009|0.200|1.000|0.333|1.000|
|keyword:7|LOG-003, LOG-017, LOG-018, LOG-006, LOG-009, LOG-012, LOG-013|0.143|1.000|0.250|1.000|
|latent:1|LOG-003|1.000|1.000|1.000|1.000|
|latent:3|LOG-003, LOG-018, LOG-012|0.333|1.000|0.500|1.000|
|latent:5|LOG-003, LOG-018, LOG-012, LOG-016, LOG-013|0.200|1.000|0.333|1.000|
|latent:7|LOG-003, LOG-018, LOG-012, LOG-016, LOG-013, LOG-005, LOG-009|0.143|1.000|0.250|1.000|

Baseline answer:

```text
Reconcile queued scans; recount the bin with two operators and post an approved inventory adjustment. [LOG-003]
Reverse the duplicate receipt through approval; enforce unique receipt event identifiers and reconcile the physical count. [LOG-018]
Correct currency using the approved purchase order; obtain broker review and reissue the consistent document set. [LOG-017]
```

The query requires one primary record. Inspect whether k>1 adds unrelated resolutions. A relevance-aware generator should retain only supported facts responsive to the question.

### Q04 — A vendor missed its quantity commitment because a press failed. What recovery is documented?

Expected: `LOG-004`. Reference: Agree a capacity recovery plan; qualify an alternate supplier and review on-time-in-full performance weekly.

|Method/k|Returned sources|Precision|Recall|F1|Fact coverage|
|---|---|---|---|---|---|
|vector:1|LOG-004|1.000|1.000|1.000|1.000|
|vector:3|LOG-004, LOG-008|0.333|1.000|0.500|1.000|
|vector:5|LOG-004, LOG-008|0.200|1.000|0.333|1.000|
|vector:7|LOG-004, LOG-008|0.143|1.000|0.250|1.000|
|hybrid:1|LOG-004|1.000|1.000|1.000|1.000|
|hybrid:3|LOG-004, LOG-008, LOG-016|0.333|1.000|0.500|1.000|
|hybrid:5|LOG-004, LOG-008, LOG-016, LOG-001, LOG-005|0.200|1.000|0.333|1.000|
|hybrid:7|LOG-004, LOG-008, LOG-016, LOG-001, LOG-005, LOG-020, LOG-012|0.143|1.000|0.250|1.000|
|keyword:1|LOG-004|1.000|1.000|1.000|1.000|
|keyword:3|LOG-004, LOG-008, LOG-001|0.333|1.000|0.500|1.000|
|keyword:5|LOG-004, LOG-008, LOG-001, LOG-002, LOG-005|0.200|1.000|0.333|1.000|
|keyword:7|LOG-004, LOG-008, LOG-001, LOG-002, LOG-005, LOG-006, LOG-012|0.143|1.000|0.250|1.000|
|latent:1|LOG-004|1.000|1.000|1.000|1.000|
|latent:3|LOG-004, LOG-015, LOG-001|0.333|1.000|0.500|1.000|
|latent:5|LOG-004, LOG-015, LOG-001, LOG-012, LOG-020|0.200|1.000|0.333|1.000|
|latent:7|LOG-004, LOG-015, LOG-001, LOG-012, LOG-020, LOG-016, LOG-003|0.143|1.000|0.250|1.000|

Baseline answer:

```text
Agree a capacity recovery plan; qualify an alternate supplier and review on-time-in-full performance weekly. [LOG-004]
Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips. [LOG-008]
```

The query requires one primary record. Inspect whether k>1 adds unrelated resolutions. A relevance-aware generator should retain only supported facts responsive to the question.

### Q05 — The import broker reports different tariff codes on invoice and entry. How should it be resolved?

Expected: `LOG-005`. Reference: Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission.

|Method/k|Returned sources|Precision|Recall|F1|Fact coverage|
|---|---|---|---|---|---|
|vector:1|LOG-005|1.000|1.000|1.000|1.000|
|vector:3|LOG-005, LOG-017, LOG-012|0.333|1.000|0.500|1.000|
|vector:5|LOG-005, LOG-017, LOG-012|0.200|1.000|0.333|1.000|
|vector:7|LOG-005, LOG-017, LOG-012|0.143|1.000|0.250|1.000|
|hybrid:1|LOG-005|1.000|1.000|1.000|1.000|
|hybrid:3|LOG-005, LOG-012, LOG-017|0.333|1.000|0.500|1.000|
|hybrid:5|LOG-005, LOG-012, LOG-017|0.200|1.000|0.333|1.000|
|hybrid:7|LOG-005, LOG-012, LOG-017|0.143|1.000|0.250|1.000|
|keyword:1|LOG-005|1.000|1.000|1.000|1.000|
|keyword:3|LOG-005, LOG-012, LOG-017|0.333|1.000|0.500|1.000|
|keyword:5|LOG-005, LOG-012, LOG-017|0.200|1.000|0.333|1.000|
|keyword:7|LOG-005, LOG-012, LOG-017|0.143|1.000|0.250|1.000|
|latent:1|LOG-005|1.000|1.000|1.000|1.000|
|latent:3|LOG-005, LOG-012, LOG-017|0.333|1.000|0.500|1.000|
|latent:5|LOG-005, LOG-012, LOG-017, LOG-002, LOG-009|0.200|1.000|0.333|1.000|
|latent:7|LOG-005, LOG-012, LOG-017, LOG-002, LOG-009, LOG-007|0.143|1.000|0.250|1.000|

Baseline answer:

```text
Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission. [LOG-005]
Correct currency using the approved purchase order; obtain broker review and reissue the consistent document set. [LOG-017]
Generate a complete packing list; validate carton counts and weights with shipping records before broker submission. [LOG-012]
```

The query requires one primary record. Inspect whether k>1 adds unrelated resolutions. A relevance-aware generator should retain only supported facts responsive to the question.

### Q06 — What should we do about crushed cartons caused by stacking?

Expected: `LOG-006`. Reference: Segregate damaged cartons; inspect contents; add no-stack handling labels and verify carrier loading plan.

|Method/k|Returned sources|Precision|Recall|F1|Fact coverage|
|---|---|---|---|---|---|
|vector:1|LOG-006|1.000|1.000|1.000|1.000|
|vector:3|LOG-006, LOG-019|0.333|1.000|0.500|1.000|
|vector:5|LOG-006, LOG-019|0.200|1.000|0.333|1.000|
|vector:7|LOG-006, LOG-019|0.143|1.000|0.250|1.000|
|hybrid:1|LOG-006|1.000|1.000|1.000|1.000|
|hybrid:3|LOG-006, LOG-019, LOG-012|0.333|1.000|0.500|1.000|
|hybrid:5|LOG-006, LOG-019, LOG-012|0.200|1.000|0.333|1.000|
|hybrid:7|LOG-006, LOG-019, LOG-012|0.143|1.000|0.250|1.000|
|keyword:1|LOG-006|1.000|1.000|1.000|1.000|
|keyword:3|LOG-006, LOG-019, LOG-012|0.333|1.000|0.500|1.000|
|keyword:5|LOG-006, LOG-019, LOG-012|0.200|1.000|0.333|1.000|
|keyword:7|LOG-006, LOG-019, LOG-012|0.143|1.000|0.250|1.000|
|latent:1|LOG-006|1.000|1.000|1.000|1.000|
|latent:3|LOG-006, LOG-019, LOG-012|0.333|1.000|0.500|1.000|
|latent:5|LOG-006, LOG-019, LOG-012, LOG-020, LOG-014|0.200|1.000|0.333|1.000|
|latent:7|LOG-006, LOG-019, LOG-012, LOG-020, LOG-014, LOG-003|0.143|1.000|0.250|1.000|

Baseline answer:

```text
Segregate damaged cartons; inspect contents; add no-stack handling labels and verify carrier loading plan. [LOG-006]
Move cartons to controlled staging; request quality inspection and validate humidity-resistant packaging. [LOG-019]
```

The query requires one primary record. Inspect whether k>1 adds unrelated resolutions. A relevance-aware generator should retain only supported facts responsive to the question.

### Q07 — How do we correct demand forecast bias after a promotion?

Expected: `LOG-007`. Reference: Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.

|Method/k|Returned sources|Precision|Recall|F1|Fact coverage|
|---|---|---|---|---|---|
|vector:1|LOG-007|1.000|1.000|1.000|1.000|
|vector:3|LOG-007|0.333|1.000|0.500|1.000|
|vector:5|LOG-007|0.200|1.000|0.333|1.000|
|vector:7|LOG-007|0.143|1.000|0.250|1.000|
|hybrid:1|LOG-007|1.000|1.000|1.000|1.000|
|hybrid:3|LOG-007, LOG-005, LOG-017|0.333|1.000|0.500|1.000|
|hybrid:5|LOG-007, LOG-005, LOG-017|0.200|1.000|0.333|1.000|
|hybrid:7|LOG-007, LOG-005, LOG-017|0.143|1.000|0.250|1.000|
|keyword:1|LOG-007|1.000|1.000|1.000|1.000|
|keyword:3|LOG-007, LOG-005, LOG-017|0.333|1.000|0.500|1.000|
|keyword:5|LOG-007, LOG-005, LOG-017|0.200|1.000|0.333|1.000|
|keyword:7|LOG-007, LOG-005, LOG-017|0.143|1.000|0.250|1.000|
|latent:1|LOG-007|1.000|1.000|1.000|1.000|
|latent:3|LOG-007, LOG-013, LOG-014|0.333|1.000|0.500|1.000|
|latent:5|LOG-007, LOG-013, LOG-014, LOG-017, LOG-005|0.200|1.000|0.333|1.000|
|latent:7|LOG-007, LOG-013, LOG-014, LOG-017, LOG-005, LOG-018, LOG-002|0.143|1.000|0.250|1.000|

Baseline answer:

```text
Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval. [LOG-007]
```

The query requires one primary record. Inspect whether k>1 adds unrelated resolutions. A relevance-aware generator should retain only supported facts responsive to the question.

### Q08 — A truck missed its dock appointment due to traffic. What is the response?

Expected: `LOG-008`. Reference: Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips.

|Method/k|Returned sources|Precision|Recall|F1|Fact coverage|
|---|---|---|---|---|---|
|vector:1|LOG-008|1.000|1.000|1.000|1.000|
|vector:3|LOG-008, LOG-015, LOG-001|0.333|1.000|0.500|1.000|
|vector:5|LOG-008, LOG-015, LOG-001|0.200|1.000|0.333|1.000|
|vector:7|LOG-008, LOG-015, LOG-001|0.143|1.000|0.250|1.000|
|hybrid:1|LOG-008|1.000|1.000|1.000|1.000|
|hybrid:3|LOG-008, LOG-001, LOG-015|0.333|1.000|0.500|1.000|
|hybrid:5|LOG-008, LOG-001, LOG-015, LOG-002, LOG-004|0.200|1.000|0.333|1.000|
|hybrid:7|LOG-008, LOG-001, LOG-015, LOG-002, LOG-004, LOG-014|0.143|1.000|0.250|1.000|
|keyword:1|LOG-008|1.000|1.000|1.000|1.000|
|keyword:3|LOG-008, LOG-001, LOG-015|0.333|1.000|0.500|1.000|
|keyword:5|LOG-008, LOG-001, LOG-015, LOG-002, LOG-004|0.200|1.000|0.333|1.000|
|keyword:7|LOG-008, LOG-001, LOG-015, LOG-002, LOG-004, LOG-014|0.143|1.000|0.250|1.000|
|latent:1|LOG-008|1.000|1.000|1.000|1.000|
|latent:3|LOG-008, LOG-015, LOG-001|0.333|1.000|0.500|1.000|
|latent:5|LOG-008, LOG-015, LOG-001, LOG-014, LOG-002|0.200|1.000|0.333|1.000|
|latent:7|LOG-008, LOG-015, LOG-001, LOG-014, LOG-002, LOG-003, LOG-013|0.143|1.000|0.250|1.000|

Baseline answer:

```text
Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips. [LOG-008]
Cap appointments by available dock doors; stagger arrival windows and reserve urgent capacity. [LOG-015]
Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning. [LOG-001]
```

The query requires one primary record. Inspect whether k>1 adds unrelated resolutions. A relevance-aware generator should retain only supported facts responsive to the question.

### Q09 — How can warehouse prevent picking the wrong look-alike variant?

Expected: `LOG-009`. Reference: Enforce item barcode verification; separate look-alike SKUs and conduct targeted picker training.

|Method/k|Returned sources|Precision|Recall|F1|Fact coverage|
|---|---|---|---|---|---|
|vector:1|LOG-009|1.000|1.000|1.000|1.000|
|vector:3|LOG-009|0.333|1.000|0.500|1.000|
|vector:5|LOG-009|0.200|1.000|0.333|1.000|
|vector:7|LOG-009|0.143|1.000|0.250|1.000|
|hybrid:1|LOG-009|1.000|1.000|1.000|1.000|
|hybrid:3|LOG-009, LOG-003, LOG-015|0.333|1.000|0.500|1.000|
|hybrid:5|LOG-009, LOG-003, LOG-015, LOG-006, LOG-016|0.200|1.000|0.333|1.000|
|hybrid:7|LOG-009, LOG-003, LOG-015, LOG-006, LOG-016, LOG-018|0.143|1.000|0.250|1.000|
|keyword:1|LOG-009|1.000|1.000|1.000|1.000|
|keyword:3|LOG-009, LOG-003, LOG-006|0.333|1.000|0.500|1.000|
|keyword:5|LOG-009, LOG-003, LOG-006, LOG-015, LOG-016|0.200|1.000|0.333|1.000|
|keyword:7|LOG-009, LOG-003, LOG-006, LOG-015, LOG-016, LOG-018|0.143|1.000|0.250|1.000|
|latent:1|LOG-009|1.000|1.000|1.000|1.000|
|latent:3|LOG-009, LOG-006, LOG-015|0.333|1.000|0.500|1.000|
|latent:5|LOG-009, LOG-006, LOG-015, LOG-018, LOG-005|0.200|1.000|0.333|1.000|
|latent:7|LOG-009, LOG-006, LOG-015, LOG-018, LOG-005, LOG-003, LOG-016|0.143|1.000|0.250|1.000|

Baseline answer:

```text
Enforce item barcode verification; separate look-alike SKUs and conduct targeted picker training. [LOG-009]
```

The query requires one primary record. Inspect whether k>1 adds unrelated resolutions. A relevance-aware generator should retain only supported facts responsive to the question.

### Q10 — What should happen if an alloy shipment has no material certificate?

Expected: `LOG-010`. Reference: Hold the batch; request the traceable material certificate and require document validation before goods receipt release.

|Method/k|Returned sources|Precision|Recall|F1|Fact coverage|
|---|---|---|---|---|---|
|vector:1|LOG-010|1.000|1.000|1.000|1.000|
|vector:3|LOG-010, LOG-011|0.333|1.000|0.500|1.000|
|vector:5|LOG-010, LOG-011|0.200|1.000|0.333|1.000|
|vector:7|LOG-010, LOG-011|0.143|1.000|0.250|1.000|
|hybrid:1|LOG-010|1.000|1.000|1.000|1.000|
|hybrid:3|LOG-010, LOG-011, LOG-004|0.333|1.000|0.500|1.000|
|hybrid:5|LOG-010, LOG-011, LOG-004, LOG-006, LOG-002|0.200|1.000|0.333|1.000|
|hybrid:7|LOG-010, LOG-011, LOG-004, LOG-006, LOG-002, LOG-001, LOG-005|0.143|1.000|0.250|1.000|
|keyword:1|LOG-010|1.000|1.000|1.000|1.000|
|keyword:3|LOG-010, LOG-011, LOG-004|0.333|1.000|0.500|1.000|
|keyword:5|LOG-010, LOG-011, LOG-004, LOG-006, LOG-001|0.200|1.000|0.333|1.000|
|keyword:7|LOG-010, LOG-011, LOG-004, LOG-006, LOG-001, LOG-002, LOG-003|0.143|1.000|0.250|1.000|
|latent:1|LOG-010|1.000|1.000|1.000|1.000|
|latent:3|LOG-010, LOG-001, LOG-019|0.333|1.000|0.500|1.000|
|latent:5|LOG-010, LOG-001, LOG-019, LOG-002, LOG-004|0.200|1.000|0.333|1.000|
|latent:7|LOG-010, LOG-001, LOG-019, LOG-002, LOG-004, LOG-017, LOG-011|0.143|1.000|0.250|1.000|

Baseline answer:

```text
Hold the batch; request the traceable material certificate and require document validation before goods receipt release. [LOG-010]
Reconnect approved shore power; quarantine if logger exceeds specification and assign a signed power handover checklist. [LOG-011]
```

The query requires one primary record. Inspect whether k>1 adds unrelated resolutions. A relevance-aware generator should retain only supported facts responsive to the question.

### Q11 — What controls address temperature excursions and reefer power interruption during handoff?

Expected: `LOG-002, LOG-011`. Reference: Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff. Reconnect approved shore power; quarantine if logger exceeds specification and assign a signed power handover checklist.

|Method/k|Returned sources|Precision|Recall|F1|Fact coverage|
|---|---|---|---|---|---|
|vector:1|LOG-011|1.000|0.500|0.667|0.500|
|vector:3|LOG-011, LOG-002, LOG-019|0.667|1.000|0.800|1.000|
|vector:5|LOG-011, LOG-002, LOG-019|0.400|1.000|0.571|1.000|
|vector:7|LOG-011, LOG-002, LOG-019|0.286|1.000|0.444|1.000|
|hybrid:1|LOG-011|1.000|0.500|0.667|0.500|
|hybrid:3|LOG-011, LOG-002, LOG-019|0.667|1.000|0.800|1.000|
|hybrid:5|LOG-011, LOG-002, LOG-019|0.400|1.000|0.571|1.000|
|hybrid:7|LOG-011, LOG-002, LOG-019|0.286|1.000|0.444|1.000|
|keyword:1|LOG-011|1.000|0.500|0.667|0.500|
|keyword:3|LOG-011, LOG-002, LOG-019|0.667|1.000|0.800|1.000|
|keyword:5|LOG-011, LOG-002, LOG-019|0.400|1.000|0.571|1.000|
|keyword:7|LOG-011, LOG-002, LOG-019|0.286|1.000|0.444|1.000|
|latent:1|LOG-011|1.000|0.500|0.667|0.500|
|latent:3|LOG-011, LOG-002, LOG-019|0.667|1.000|0.800|1.000|
|latent:5|LOG-011, LOG-002, LOG-019, LOG-013, LOG-020|0.400|1.000|0.571|1.000|
|latent:7|LOG-011, LOG-002, LOG-019, LOG-013, LOG-020, LOG-005|0.286|1.000|0.444|1.000|

Baseline answer:

```text
Reconnect approved shore power; quarantine if logger exceeds specification and assign a signed power handover checklist. [LOG-011]
Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff. [LOG-002]
Move cartons to controlled staging; request quality inspection and validate humidity-resistant packaging. [LOG-019]
```

A one-source budget cannot cover both labels. Compare k=1 with k=3; the missing evidence is a retrieval limitation, not necessarily a generation error.

### Q12 — What documentation is needed when tariff classification and packing list are both incorrect?

Expected: `LOG-005, LOG-012`. Reference: Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission. Generate a complete packing list; validate carton counts and weights with shipping records before broker submission.

|Method/k|Returned sources|Precision|Recall|F1|Fact coverage|
|---|---|---|---|---|---|
|vector:1|LOG-005|1.000|0.500|0.667|0.500|
|vector:3|LOG-005, LOG-012|0.667|1.000|0.800|1.000|
|vector:5|LOG-005, LOG-012|0.400|1.000|0.571|1.000|
|vector:7|LOG-005, LOG-012|0.286|1.000|0.444|1.000|
|hybrid:1|LOG-005|1.000|0.500|0.667|0.500|
|hybrid:3|LOG-005, LOG-012, LOG-003|0.667|1.000|0.800|1.000|
|hybrid:5|LOG-005, LOG-012, LOG-003, LOG-008, LOG-001|0.400|1.000|0.571|1.000|
|hybrid:7|LOG-005, LOG-012, LOG-003, LOG-008, LOG-001, LOG-016, LOG-009|0.286|1.000|0.444|1.000|
|keyword:1|LOG-005|1.000|0.500|0.667|0.500|
|keyword:3|LOG-005, LOG-012, LOG-001|0.667|1.000|0.800|1.000|
|keyword:5|LOG-005, LOG-012, LOG-001, LOG-003, LOG-008|0.400|1.000|0.571|1.000|
|keyword:7|LOG-005, LOG-012, LOG-001, LOG-003, LOG-008, LOG-009, LOG-016|0.286|1.000|0.444|1.000|
|latent:1|LOG-005|1.000|0.500|0.667|0.500|
|latent:3|LOG-005, LOG-012, LOG-017|0.667|1.000|0.800|1.000|
|latent:5|LOG-005, LOG-012, LOG-017, LOG-003, LOG-018|0.400|1.000|0.571|1.000|
|latent:7|LOG-005, LOG-012, LOG-017, LOG-003, LOG-018, LOG-001, LOG-009|0.286|1.000|0.444|1.000|

Baseline answer:

```text
Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission. [LOG-005]
Generate a complete packing list; validate carton counts and weights with shipping records before broker submission. [LOG-012]
```

A one-source budget cannot cover both labels. Compare k=1 with k=3; the missing evidence is a retrieval limitation, not necessarily a generation error.

### Q13 — How can we manage low stock from lead-time increases and forecast bias?

Expected: `LOG-007, LOG-013`. Reference: Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval. Review lead-time variability; update approved reorder point and safety stock; raise replenishment exception.

|Method/k|Returned sources|Precision|Recall|F1|Fact coverage|
|---|---|---|---|---|---|
|vector:1|LOG-013|1.000|0.500|0.667|0.500|
|vector:3|LOG-013, LOG-007|0.667|1.000|0.800|1.000|
|vector:5|LOG-013, LOG-007|0.400|1.000|0.571|1.000|
|vector:7|LOG-013, LOG-007|0.286|1.000|0.444|1.000|
|hybrid:1|LOG-013|1.000|0.500|0.667|0.500|
|hybrid:3|LOG-013, LOG-007, LOG-003|0.667|1.000|0.800|1.000|
|hybrid:5|LOG-013, LOG-007, LOG-003, LOG-004, LOG-012|0.400|1.000|0.571|1.000|
|hybrid:7|LOG-013, LOG-007, LOG-003, LOG-004, LOG-012, LOG-008, LOG-006|0.286|1.000|0.444|1.000|
|keyword:1|LOG-013|1.000|0.500|0.667|0.500|
|keyword:3|LOG-013, LOG-007, LOG-003|0.667|1.000|0.800|1.000|
|keyword:5|LOG-013, LOG-007, LOG-003, LOG-004, LOG-006|0.400|1.000|0.571|1.000|
|keyword:7|LOG-013, LOG-007, LOG-003, LOG-004, LOG-006, LOG-008, LOG-012|0.286|1.000|0.444|1.000|
|latent:1|LOG-013|1.000|0.500|0.667|0.500|
|latent:3|LOG-013, LOG-007, LOG-017|0.667|1.000|0.800|1.000|
|latent:5|LOG-013, LOG-007, LOG-017, LOG-003, LOG-006|0.400|1.000|0.571|1.000|
|latent:7|LOG-013, LOG-007, LOG-017, LOG-003, LOG-006, LOG-018, LOG-004|0.286|1.000|0.444|1.000|

Baseline answer:

```text
Review lead-time variability; update approved reorder point and safety stock; raise replenishment exception. [LOG-013]
Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval. [LOG-007]
```

A one-source budget cannot cover both labels. Compare k=1 with k=3; the missing evidence is a retrieval limitation, not necessarily a generation error.

### Q14 — How do we improve supplier delivery recovery and OTIF reporting?

Expected: `LOG-004, LOG-016`. Reference: Agree a capacity recovery plan; qualify an alternate supplier and review on-time-in-full performance weekly. Define OTIF against committed receipt date and full ordered quantity; reconcile the scorecard to receiving events.

|Method/k|Returned sources|Precision|Recall|F1|Fact coverage|
|---|---|---|---|---|---|
|vector:1|LOG-016|1.000|0.500|0.667|0.500|
|vector:3|LOG-016, LOG-020, LOG-004|0.667|1.000|0.800|1.000|
|vector:5|LOG-016, LOG-020, LOG-004|0.400|1.000|0.571|1.000|
|vector:7|LOG-016, LOG-020, LOG-004|0.286|1.000|0.444|1.000|
|hybrid:1|LOG-016|1.000|0.500|0.667|0.500|
|hybrid:3|LOG-016, LOG-004, LOG-020|0.667|1.000|0.800|1.000|
|hybrid:5|LOG-016, LOG-004, LOG-020, LOG-001, LOG-018|0.400|1.000|0.571|1.000|
|hybrid:7|LOG-016, LOG-004, LOG-020, LOG-001, LOG-018, LOG-010, LOG-003|0.286|1.000|0.444|1.000|
|keyword:1|LOG-016|1.000|0.500|0.667|0.500|
|keyword:3|LOG-016, LOG-004, LOG-020|0.667|1.000|0.800|1.000|
|keyword:5|LOG-016, LOG-004, LOG-020, LOG-001, LOG-010|0.400|1.000|0.571|1.000|
|keyword:7|LOG-016, LOG-004, LOG-020, LOG-001, LOG-010, LOG-018, LOG-002|0.286|1.000|0.444|1.000|
|latent:1|LOG-016|1.000|0.500|0.667|0.500|
|latent:3|LOG-016, LOG-020, LOG-004|0.667|1.000|0.800|1.000|
|latent:5|LOG-016, LOG-020, LOG-004, LOG-018, LOG-017|0.400|1.000|0.571|1.000|
|latent:7|LOG-016, LOG-020, LOG-004, LOG-018, LOG-017, LOG-015, LOG-010|0.286|1.000|0.444|1.000|

Baseline answer:

```text
Define OTIF against committed receipt date and full ordered quantity; reconcile the scorecard to receiving events. [LOG-016]
Obtain signed proof of delivery; reconcile receiving confirmation and enable retry with duplicate protection. [LOG-020]
Agree a capacity recovery plan; qualify an alternate supplier and review on-time-in-full performance weekly. [LOG-004]
```

A one-source budget cannot cover both labels. Compare k=1 with k=3; the missing evidence is a retrieval limitation, not necessarily a generation error.

### Q15 — How should a hub handle late trucks and overlapping dock appointments?

Expected: `LOG-008, LOG-015`. Reference: Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips. Cap appointments by available dock doors; stagger arrival windows and reserve urgent capacity.

|Method/k|Returned sources|Precision|Recall|F1|Fact coverage|
|---|---|---|---|---|---|
|vector:1|LOG-008|1.000|0.500|0.667|0.500|
|vector:3|LOG-008, LOG-015|0.667|1.000|0.800|1.000|
|vector:5|LOG-008, LOG-015|0.400|1.000|0.571|1.000|
|vector:7|LOG-008, LOG-015|0.286|1.000|0.444|1.000|
|hybrid:1|LOG-008|1.000|0.500|0.667|0.500|
|hybrid:3|LOG-008, LOG-015, LOG-001|0.667|1.000|0.800|1.000|
|hybrid:5|LOG-008, LOG-015, LOG-001, LOG-002, LOG-003|0.400|1.000|0.571|1.000|
|hybrid:7|LOG-008, LOG-015, LOG-001, LOG-002, LOG-003, LOG-014, LOG-010|0.286|1.000|0.444|1.000|
|keyword:1|LOG-008|1.000|0.500|0.667|0.500|
|keyword:3|LOG-008, LOG-015, LOG-001|0.667|1.000|0.800|1.000|
|keyword:5|LOG-008, LOG-015, LOG-001, LOG-002, LOG-003|0.400|1.000|0.571|1.000|
|keyword:7|LOG-008, LOG-015, LOG-001, LOG-002, LOG-003, LOG-004, LOG-005|0.286|1.000|0.444|1.000|
|latent:1|LOG-008|1.000|0.500|0.667|0.500|
|latent:3|LOG-008, LOG-015, LOG-001|0.667|1.000|0.800|1.000|
|latent:5|LOG-008, LOG-015, LOG-001, LOG-002, LOG-014|0.400|1.000|0.571|1.000|
|latent:7|LOG-008, LOG-015, LOG-001, LOG-002, LOG-014, LOG-003, LOG-017|0.286|1.000|0.444|1.000|

Baseline answer:

```text
Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips. [LOG-008]
Cap appointments by available dock doors; stagger arrival windows and reserve urgent capacity. [LOG-015]
```

A one-source budget cannot cover both labels. Compare k=1 with k=3; the missing evidence is a retrieval limitation, not necessarily a generation error.

## Unsupported-query analysis

|Question|Abstained?|Returned IDs|Interpretation|
|---|---|---|---|
|What is the orbital radius of Neptune?|True|none|Correct fallback for this unsupported question|
|How to tune a violin?|True|none|Correct fallback for this unsupported question|
|What is the current fuel surcharge for carrier X?|False|LOG-014|False answer: related terms are not evidence for the requested fact|
|Give a legal ruling on international tariffs.|True|none|Correct fallback for this unsupported question|

The negative set is deliberately tiny. Report its results separately from positive recall. Do not deploy a threshold tuned on these four examples without independent testing.

