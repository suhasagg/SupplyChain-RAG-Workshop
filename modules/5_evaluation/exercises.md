# Module 5 Exercises: Evaluation & Metrics

## How to work through this module
Run the demo first, predict the result, then execute the snippets from the repository root. For module 6 tool imports, use `cd modules/6_agentic_rag` first. Each exercise has a runnable starting point, an acceptance condition and debugging advice. The offline solutions are in `solutions.py`; the optional live examples require a configured environment and incur provider usage.

## Exercise 1: Calculate Precision, Recall, F1 (Easy)

**Objective.** Calculate metrics by hand for three retrieved IDs and two labeled IDs, then verify.

**Starter code**
```python
from workshop import metrics
print(metrics(["LOG-001","LOG-002","LOG-003"],["LOG-001","LOG-002"],3))
```

**Acceptance criteria.** P=2/3, R=1, F1=.8, MRR=1.

**Debugging and interpretation.** Deduplicate IDs and state denominator convention.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 2: Evaluate All Queries (Easy)

**Objective.** Run baseline evaluation and inspect every row.

**Starter code**
```python
from workshop import evaluate
e=evaluate(k=3)
print(e["means"]);print([(r["query_id"],r["recall"]) for r in e["rows"]])
```

**Acceptance criteria.** 15 labeled positive queries, macro metrics and row-level results.

**Debugging and interpretation.** 100% recall does not mean every returned record is relevant or that every possible query works.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 3: Compare Different k Values (Easy)

**Objective.** Compare k=1,3,5,7; explain recall and precision tradeoff.

**Starter code**
```python
from workshop import Search,evaluate
s=Search()
for k in (1,3,5,7):print(k,evaluate(s,k)["means"])
```

**Acceptance criteria.** Multi-source recall is limited at k=1; larger k can increase distractors.

**Debugging and interpretation.** Compare context words and macro F1, not just recall.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 4: LLM-as-Judge for Groundedness (Medium)

**Objective.** Run the optional judge on a supported and unsupported claim, using the actual provided evidence.

**Starter code**
```python
from live import judge
print(judge("Can the batch be released?","Release is approved.","[LOG-010] Hold batch pending certificate.","Hold the batch."))
```

**Acceptance criteria.** A good judge should flag the unsupported approval; actual scores depend on model.

**Debugging and interpretation.** Do not treat judge output as calibrated truth. Validate types and compare with human judgment.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 5: LLM-as-Judge for Completeness (Medium)

**Objective.** Use a two-source reference and compare an answer that omits the power-handover action.

**Starter code**
```python
from live import judge
print(judge("What are the two controls?","Quarantine the lot.","Quarantine affected lot. Assign signed power handover checklist.","Quarantine and assign a signed power handover checklist."))
```

**Acceptance criteria.** A complete answer should mention both required controls. Live scores are not predetermined.

**Debugging and interpretation.** Check reference quality and distinguish completeness from faithfulness.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 6: Failure Analysis (Medium)

**Objective.** List misses at k=1 and classify by retrieval vs generation.

**Starter code**
```python
from workshop import evaluate
e=evaluate(k=1)
for r in e["rows"]:
 if r["recall"]<1:print(r["query_id"],set(r["expected"])-set(r["retrieved"]))
```

**Acceptance criteria.** The multi-source cases expose the one-slot limitation.

**Debugging and interpretation.** Increasing k cannot fix an unsupported-query scope error; diagnose separately.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 7: Track Latency and Cost (Medium)

**Objective.** Inspect per-query timing and estimate costs with explicit token counts and rates.

**Starter code**
```python
from workshop import cost_estimate,evaluate
e=evaluate();print(e["means"]["latency_ms"]);print(cost_estimate(1000,150,.15,.60))
```

**Acceptance criteria.** Illustrative USD estimate, not billed usage.

**Debugging and interpretation.** Use provider-reported tokens for live calls, include embeddings and judges, verify current rates.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 8: Implement a Release Gate (Medium)

**Objective.** Create pass/review/block examples and an independent abstention criterion.

**Starter code**
```python
from workshop import release_gate
for recall in (1,.8,.5):print(release_gate({"recall":recall,"citation_valid":1,"extractive_groundedness":1,"exact_fact_coverage":1}))
```

**Acceptance criteria.** PASS (offline regression only), REVIEW, BLOCK.

**Debugging and interpretation.** Gate does not imply production readiness; add hard negatives and authorization checks.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Bonus: Create Comprehensive Evaluation Report (Challenge)

**Objective.** Generate the JSON grid, identify best configurations for distinct goals, and write a release recommendation.

**Starter code**
```python
from experiments import run_5
d=run_5();print(d["release_gate"]);print(d["negative_cases"])
```

**Acceptance criteria.** Includes 16 configurations, actual answers and four negatives.

**Debugging and interpretation.** Keep negative behavior separate from positive retrieval recall; document unexecuted live judges.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Quick Reference

```bash
python modules/5_evaluation/demo.py
python modules/5_evaluation/solutions.py
# Optional: install full requirements and configure .env first
python modules/5_evaluation/demo.py --live
```

## Key Concepts Summary
- **Calculate Precision, Recall, F1:** P=2/3, R=1, F1=.8, MRR=1.
- **Evaluate All Queries:** 15 labeled positive queries, macro metrics and row-level results.
- **Compare Different k Values:** Multi-source recall is limited at k=1; larger k can increase distractors.
- **LLM-as-Judge for Groundedness:** A good judge should flag the unsupported approval; actual scores depend on model.
- **LLM-as-Judge for Completeness:** A complete answer should mention both required controls. Live scores are not predetermined.
- **Failure Analysis:** The multi-source cases expose the one-slot limitation.
- **Track Latency and Cost:** Illustrative USD estimate, not billed usage.
- **Implement a Release Gate:** PASS (offline regression only), REVIEW, BLOCK.
- **Create Comprehensive Evaluation Report:** Includes 16 configurations, actual answers and four negatives.

## Next Steps
Inspect the generated JSON analysis and explain one measured trade-off in your own words. Run the next module only after reproducing the baseline. Do not treat synthetic benchmark results or an untested live example as deployment certification.

## Additional practical analysis worksheet
Use the following cases to practice diagnosis and record your own results before reading the saved solution. The labeled IDs are provided so you can distinguish evidence coverage from a plausible answer.

### Q01: What should planning do when a container misses its ocean vessel cutoff?

**Labeled evidence:** LOG-001. **Exercise:** Calculate precision and recall for k=1 and k=3 using labels LOG-001; explain how the source budget affects completeness and record missing/extra IDs.

**Evidence to verify:** Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning.

### Q03: How do we resolve a physical count discrepancy from queued mobile picks?

**Labeled evidence:** LOG-003. **Exercise:** Calculate precision and recall for k=1 and k=3 using labels LOG-003; explain how the source budget affects completeness and record missing/extra IDs.

**Evidence to verify:** Reconcile queued scans; recount the bin with two operators and post an approved inventory adjustment.

### Q05: The import broker reports different tariff codes on invoice and entry. How should it be resolved?

**Labeled evidence:** LOG-005. **Exercise:** Calculate precision and recall for k=1 and k=3 using labels LOG-005; explain how the source budget affects completeness and record missing/extra IDs.

**Evidence to verify:** Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission.

### Q07: How do we correct demand forecast bias after a promotion?

**Labeled evidence:** LOG-007. **Exercise:** Calculate precision and recall for k=1 and k=3 using labels LOG-007; explain how the source budget affects completeness and record missing/extra IDs.

**Evidence to verify:** Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.

### Q09: How can warehouse prevent picking the wrong look-alike variant?

**Labeled evidence:** LOG-009. **Exercise:** Calculate precision and recall for k=1 and k=3 using labels LOG-009; explain how the source budget affects completeness and record missing/extra IDs.

**Evidence to verify:** Enforce item barcode verification; separate look-alike SKUs and conduct targeted picker training.

### Q11: What controls address temperature excursions and reefer power interruption during handoff?

**Labeled evidence:** LOG-002, LOG-011. **Exercise:** Calculate precision and recall for k=1 and k=3 using labels LOG-002, LOG-011; explain how the source budget affects completeness and record missing/extra IDs.

**Evidence to verify:** Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.

### Q13: How can we manage low stock from lead-time increases and forecast bias?

**Labeled evidence:** LOG-007, LOG-013. **Exercise:** Calculate precision and recall for k=1 and k=3 using labels LOG-007, LOG-013; explain how the source budget affects completeness and record missing/extra IDs.

**Evidence to verify:** Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.

### Q15: How should a hub handle late trucks and overlapping dock appointments?

**Labeled evidence:** LOG-008, LOG-015. **Exercise:** Calculate precision and recall for k=1 and k=3 using labels LOG-008, LOG-015; explain how the source budget affects completeness and record missing/extra IDs.

**Evidence to verify:** Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips.
