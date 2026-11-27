# Module 1 Exercises: Embeddings & Similarity Search

## How to work through this module
Run the demo first, predict the result, then execute the snippets from the repository root. For module 6 tool imports, use `cd modules/6_agentic_rag` first. Each exercise has a runnable starting point, an acceptance condition and debugging advice. The offline solutions are in `solutions.py`; the optional live examples require a configured environment and incur provider usage.

## Exercise 1: Change the Search Query (Easy)

**Objective.** Replace the vessel-cutoff query with a cold-chain power interruption query; identify the top record.

**Starter code**
```python
from workshop import Search
s=Search()
print(s.rank("reefer power disconnected during dwell",3))
```

**Acceptance criteria.** LOG-011 should be inspected as the power-interruption record. LOG-002 is related but describes a measured excursion.

**Debugging and interpretation.** If LOG-002 appears first, examine query vocabulary, scores and the exact root-cause sentence before judging a failure.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 2: Adjust the Number of Results (Easy)

**Objective.** Run k=1, 3 and 5 on the same question; compare ranked IDs and count extra records.

**Starter code**
```python
from workshop import Search
s=Search()
for k in (1,3,5): print(k,[h["id"] for h in s.rank("missed vessel cutoff",k)])
```

**Acceptance criteria.** Lists are prefixes for deterministic similarity ranking; k is a maximum, not a guarantee of relevance.

**Debugging and interpretation.** Do not change query or model while varying k. Compare against Q01 labels.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 3: Add a Similarity Threshold (Easy)

**Objective.** Sweep score thresholds; test one valid and one unsupported query.

**Starter code**
```python
from workshop import Search
s=Search()
for threshold in (.05,.15,.3,.5):
 print(threshold,s.rank("vessel cutoff",5,threshold=threshold))
```

**Acceptance criteria.** Higher thresholds remove candidates; sufficiently high thresholds can remove relevant evidence.

**Debugging and interpretation.** Use cosine threshold only on cosine scores. RRF scores are on a much smaller scale. Test hard negatives, not only Neptune.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 4: Compare Two Queries (Easy)

**Objective.** Measure cosine between a container-rollover query and a dock appointment query, then inspect the results.

**Starter code**
```python
from workshop import Search
s=Search();v=s.vectorizer.transform(["container rollover after cutoff","late truck dock appointment"])
print((v@v.T).toarray())
```

**Acceptance criteria.** A symmetric 2x2 matrix with unit diagonal for nonzero vectors. Similarity is not probability.

**Debugging and interpretation.** Check zero vectors, repeated terms and exact vocabulary. Compare with latent mode as a separate representation.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 5: Test Semantic Understanding (Medium)

**Objective.** Create three paraphrases of a missed sailing and compare sparse versus latent rankings; run actual OpenAI embeddings only if configured.

**Starter code**
```python
from workshop import Search
s=Search()
for q in ["container missed vessel cutoff","ship missed gate deadline","ocean cargo rolled to next sailing"]:
 print(q,s.rank(q,3,"vector"),s.rank(q,3,"latent"))
```

**Acceptance criteria.** Paraphrases can yield different ranks. SVD is corpus-specific; no pretrained semantic understanding is implied.

**Debugging and interpretation.** If terms are absent from the vocabulary, query vector may be zero. Inspect tokenization before claiming model weakness.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 6: Filter by Category (Medium)

**Objective.** Compare unfiltered and Transport-only results for shipment delay.

**Starter code**
```python
from workshop import Search
s=Search()
a=s.rank("shipment delay",5,filters={"category":"Transport"})
assert all(x["category"]=="Transport" for x in a)
```

**Acceptance criteria.** Only eligible category records remain; the filtered set can contain fewer than five.

**Debugging and interpretation.** Filter exact values; an explicit category is distinct from authorization scope. Do not filter cross-topic queries blindly.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 7: Batch vs Single Embedding (Medium)

**Objective.** Time a local batch transform versus individual transforms on all benchmark queries.

**Starter code**
```python
from time import perf_counter
from workshop import Search,load_queries
s=Search();qs=[x["question"] for x in load_queries()]
t=perf_counter();s.vectorizer.transform(qs);print(perf_counter()-t)
t=perf_counter();[s.vectorizer.transform([q]) for q in qs];print(perf_counter()-t)
```

**Acceptance criteria.** Record timings, count operations, and repeat to reduce noise. Live API batching has separate costs and latency.

**Debugging and interpretation.** Warm up before timing; compare equal work. Avoid comparing local timings with provider network requests.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Bonus: Similarity Matrix Heatmap (Challenge)

**Objective.** Generate and inspect the saved matrix, then compare same-category and cross-category pairs.

**Starter code**
```python
from experiments import run_1
run_1()
# Open analysis/embedding_similarity.png
```

**Acceptance criteria.** A 20x20 image; compare LOG-002/LOG-011 and LOG-005/LOG-012.

**Debugging and interpretation.** A visual cluster is not a label; inspect actual records and pairwise distances.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Quick Reference

```bash
python modules/1_embeddings/demo.py
python modules/1_embeddings/solutions.py
# Optional: install full requirements and configure .env first
python modules/1_embeddings/demo.py --live
```

## Key Concepts Summary
- **Change the Search Query:** LOG-011 should be inspected as the power-interruption record. LOG-002 is related but describes a measured excursion.
- **Adjust the Number of Results:** Lists are prefixes for deterministic similarity ranking; k is a maximum, not a guarantee of relevance.
- **Add a Similarity Threshold:** Higher thresholds remove candidates; sufficiently high thresholds can remove relevant evidence.
- **Compare Two Queries:** A symmetric 2x2 matrix with unit diagonal for nonzero vectors. Similarity is not probability.
- **Test Semantic Understanding:** Paraphrases can yield different ranks. SVD is corpus-specific; no pretrained semantic understanding is implied.
- **Filter by Category:** Only eligible category records remain; the filtered set can contain fewer than five.
- **Batch vs Single Embedding:** Record timings, count operations, and repeat to reduce noise. Live API batching has separate costs and latency.
- **Similarity Matrix Heatmap:** A 20x20 image; compare LOG-002/LOG-011 and LOG-005/LOG-012.

## Next Steps
Inspect the generated JSON analysis and explain one measured trade-off in your own words. Run the next module only after reproducing the baseline. Do not treat synthetic benchmark results or an untested live example as deployment certification.

## Additional practical analysis worksheet
Use the following cases to practice diagnosis and record your own results before reading the saved solution. The labeled IDs are provided so you can distinguish evidence coverage from a plausible answer.

### Q01: What should planning do when a container misses its ocean vessel cutoff?

**Labeled evidence:** LOG-001. **Exercise:** Create a paraphrase of the cause "Late gate-in and insufficient cutoff buffer." without copying the title. Compare sparse and latent top-3 results and note the rank of LOG-001.

**Evidence to verify:** Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning.

### Q03: How do we resolve a physical count discrepancy from queued mobile picks?

**Labeled evidence:** LOG-003. **Exercise:** Create a paraphrase of the cause "Unsynchronized mobile pick transactions." without copying the title. Compare sparse and latent top-3 results and note the rank of LOG-003.

**Evidence to verify:** Reconcile queued scans; recount the bin with two operators and post an approved inventory adjustment.

### Q05: The import broker reports different tariff codes on invoice and entry. How should it be resolved?

**Labeled evidence:** LOG-005. **Exercise:** Create a paraphrase of the cause "Tariff code mismatch between invoice and customs entry." without copying the title. Compare sparse and latent top-3 results and note the rank of LOG-005.

**Evidence to verify:** Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission.

### Q07: How do we correct demand forecast bias after a promotion?

**Labeled evidence:** LOG-007. **Exercise:** Create a paraphrase of the cause "Promotional uplift was retained after the event ended." without copying the title. Compare sparse and latent top-3 results and note the rank of LOG-007.

**Evidence to verify:** Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.

### Q09: How can warehouse prevent picking the wrong look-alike variant?

**Labeled evidence:** LOG-009. **Exercise:** Create a paraphrase of the cause "Location-only scanning and visually similar packaging." without copying the title. Compare sparse and latent top-3 results and note the rank of LOG-009.

**Evidence to verify:** Enforce item barcode verification; separate look-alike SKUs and conduct targeted picker training.

### Q11: What controls address temperature excursions and reefer power interruption during handoff?

**Labeled evidence:** LOG-002, LOG-011. **Exercise:** Create a paraphrase of the cause "Unpowered transfer and open door during cross-dock handling." without copying the title. Compare sparse and latent top-3 results and note the rank of LOG-002.

**Evidence to verify:** Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.

### Q13: How can we manage low stock from lead-time increases and forecast bias?

**Labeled evidence:** LOG-007, LOG-013. **Exercise:** Create a paraphrase of the cause "Promotional uplift was retained after the event ended." without copying the title. Compare sparse and latent top-3 results and note the rank of LOG-007.

**Evidence to verify:** Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.

### Q15: How should a hub handle late trucks and overlapping dock appointments?

**Labeled evidence:** LOG-008, LOG-015. **Exercise:** Create a paraphrase of the cause "Inaccurate travel-time estimate and missing milestone alert." without copying the title. Compare sparse and latent top-3 results and note the rank of LOG-008.

**Evidence to verify:** Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips.
