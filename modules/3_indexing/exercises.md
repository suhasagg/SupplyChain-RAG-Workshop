# Module 3 Exercises: Indexing Strategies

## How to work through this module
Run the demo first, predict the result, then execute the snippets from the repository root. For module 6 tool imports, use `cd modules/6_agentic_rag` first. Each exercise has a runnable starting point, an acceptance condition and debugging advice. The offline solutions are in `solutions.py`; the optional live examples require a configured environment and incur provider usage.

## Exercise 1: Change the Query (Easy)

**Objective.** Search for a duplicate receipt and inspect five index routes.

**Starter code**
```python
from workshop import Search
s=Search()
for m in ("vector","tree","summary","keyword","hybrid"):print(m,s.rank("duplicate receipt event",3,m))
```

**Acceptance criteria.** LOG-018 is labeled evidence for duplicate receipts. Summary intentionally reads the full catalog.

**Debugging and interpretation.** Do not compare the number returned by summary to top-k without changing the denominator.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 2: Adjust the Number of Results (Easy)

**Objective.** Sweep k on a supplier question with two relevant records.

**Starter code**
```python
from workshop import Search
s=Search()
for k in (1,3,5):print(k,s.rank("supplier delivery recovery and OTIF reporting",k))
```

**Acceptance criteria.** k=1 cannot retrieve both LOG-004 and LOG-016.

**Debugging and interpretation.** Examine per-query recall rather than MRR alone.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 3: Change the Tree Index Branch Factor (Easy)

**Objective.** Compare 1, 2 and 3 categories for truck and dock overlap.

**Starter code**
```python
from workshop import Search
s=Search()
for b in (1,2,3):print(b,[(x["category"],x["id"]) for x in s.rank("late truck and dock appointment overlap",5,"tree",branch_factor=b)])
```

**Acceptance criteria.** One branch may exclude one required category.

**Debugging and interpretation.** Offline branch scoring scans leaves, so do not claim an ANN speedup. In live LlamaIndex inspect generated tree separately.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 4: Test a Keyword-Specific Query (Easy)

**Objective.** Try SHP-1002, tariff code and OTIF. Compare with a natural-language paraphrase.

**Starter code**
```python
from workshop import Search
s=Search()
for q in ("SHP-1002","tariff classification","OTIF","refrigerated trailer lost power"):print(q,s.rank(q,3,"keyword"))
```

**Acceptance criteria.** Exact identifiers and jargon are useful keyword signals. Exact lookup still has stronger guarantees.

**Debugging and interpretation.** Tokenization splits hyphenated IDs; a score match is not equivalent to exact ID equality.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 5: Compare Index Types Side-by-Side (Medium)

**Objective.** Run index experiment and compare recall, MRR and context words at fixed k.

**Starter code**
```python
from experiments import run_3
for method,row in run_3()["comparison"].items():print(method,row)
```

**Acceptance criteria.** Vector, summary, tree, keyword, hybrid and latent reported separately.

**Debugging and interpretation.** Summary uses k=20; compare it as broad coverage rather than unfairly ranking its precision against k=3.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 6: Save and Load an Index (Medium)

**Objective.** Rebuild offline from a verified JSON record snapshot; optionally persist LlamaIndex storage.

**Starter code**
```python
from workshop import Search
from tempfile import TemporaryDirectory
from pathlib import Path
import json
s=Search()
with TemporaryDirectory() as d:
 p=Path(d)/"snapshot.json";s.persist(p)
 assert s.rank("vessel cutoff")==Search(json.loads(p.read_text())).rank("vessel cutoff")
```

**Acceptance criteria.** Stable source IDs and rankings after reload.

**Debugging and interpretation.** Do not load untrusted pickles. Verify dimensions, metadata and source version on live load.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 7: Add Metadata Filtering (Medium)

**Objective.** Compare same query with and without a hub/category filter.

**Starter code**
```python
from workshop import Search
s=Search();q="packing list clearance"
print(s.rank(q,3));print(s.rank(q,3,filters={"category":"Customs","hub":"Pune"}))
```

**Acceptance criteria.** Filtered results satisfy both constraints; LOG-012 is the Pune packing-list record.

**Debugging and interpretation.** Do not use restrictive filters for a query requiring several hubs unless the user requested them.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 8: Benchmark Index Build Time (Medium)

**Objective.** Measure build time separately from retrieval. Repeat five times; report median.

**Starter code**
```python
from time import perf_counter
from statistics import median
from workshop import Search
times=[]
for _ in range(5):
 t=perf_counter();Search();times.append((perf_counter()-t)*1000)
print(median(times))
```

**Acceptance criteria.** Local index construction timing, not a production SLA.

**Debugging and interpretation.** For live index types include embedding and generated summary/keyword calls, and avoid repeated paid builds without budget.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Bonus: Simple Hybrid Search (Challenge)

**Objective.** Inspect two rankings and fuse using reciprocal rank. Compare hybrid rank at fixed k.

**Starter code**
```python
from workshop import Search
s=Search();q="reefer power temperature"
for m in ("vector","keyword","hybrid"):print(m,s.rank(q,3,m))
```

**Acceptance criteria.** Hybrid uses rank-based values near hundredths, not cosine.

**Debugging and interpretation.** Deduplicate source IDs, use separate threshold calibration and test exact ID hard negatives.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Quick Reference

```bash
python modules/3_indexing/demo.py
python modules/3_indexing/solutions.py
# Optional: install full requirements and configure .env first
python modules/3_indexing/demo.py --live
```

## Key Concepts Summary
- **Change the Query:** LOG-018 is labeled evidence for duplicate receipts. Summary intentionally reads the full catalog.
- **Adjust the Number of Results:** k=1 cannot retrieve both LOG-004 and LOG-016.
- **Change the Tree Index Branch Factor:** One branch may exclude one required category.
- **Test a Keyword-Specific Query:** Exact identifiers and jargon are useful keyword signals. Exact lookup still has stronger guarantees.
- **Compare Index Types Side-by-Side:** Vector, summary, tree, keyword, hybrid and latent reported separately.
- **Save and Load an Index:** Stable source IDs and rankings after reload.
- **Add Metadata Filtering:** Filtered results satisfy both constraints; LOG-012 is the Pune packing-list record.
- **Benchmark Index Build Time:** Local index construction timing, not a production SLA.
- **Simple Hybrid Search:** Hybrid uses rank-based values near hundredths, not cosine.

## Next Steps
Inspect the generated JSON analysis and explain one measured trade-off in your own words. Run the next module only after reproducing the baseline. Do not treat synthetic benchmark results or an untested live example as deployment certification.

## Additional practical analysis worksheet
Use the following cases to practice diagnosis and record your own results before reading the saved solution. The labeled IDs are provided so you can distinguish evidence coverage from a plausible answer.

### Q01: What should planning do when a container misses its ocean vessel cutoff?

**Labeled evidence:** LOG-001. **Exercise:** Compare vector, keyword, tree and hybrid for this query at k=3. Inspect if the Transport branch contains all relevant records; write a reason for any extra hit.

**Evidence to verify:** Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning.

### Q03: How do we resolve a physical count discrepancy from queued mobile picks?

**Labeled evidence:** LOG-003. **Exercise:** Compare vector, keyword, tree and hybrid for this query at k=3. Inspect if the Inventory branch contains all relevant records; write a reason for any extra hit.

**Evidence to verify:** Reconcile queued scans; recount the bin with two operators and post an approved inventory adjustment.

### Q05: The import broker reports different tariff codes on invoice and entry. How should it be resolved?

**Labeled evidence:** LOG-005. **Exercise:** Compare vector, keyword, tree and hybrid for this query at k=3. Inspect if the Customs branch contains all relevant records; write a reason for any extra hit.

**Evidence to verify:** Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission.

### Q07: How do we correct demand forecast bias after a promotion?

**Labeled evidence:** LOG-007. **Exercise:** Compare vector, keyword, tree and hybrid for this query at k=3. Inspect if the Inventory branch contains all relevant records; write a reason for any extra hit.

**Evidence to verify:** Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.

### Q09: How can warehouse prevent picking the wrong look-alike variant?

**Labeled evidence:** LOG-009. **Exercise:** Compare vector, keyword, tree and hybrid for this query at k=3. Inspect if the Warehouse branch contains all relevant records; write a reason for any extra hit.

**Evidence to verify:** Enforce item barcode verification; separate look-alike SKUs and conduct targeted picker training.

### Q11: What controls address temperature excursions and reefer power interruption during handoff?

**Labeled evidence:** LOG-002, LOG-011. **Exercise:** Compare vector, keyword, tree and hybrid for this query at k=3. Inspect if the Cold Chain branch contains all relevant records; write a reason for any extra hit.

**Evidence to verify:** Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.

### Q13: How can we manage low stock from lead-time increases and forecast bias?

**Labeled evidence:** LOG-007, LOG-013. **Exercise:** Compare vector, keyword, tree and hybrid for this query at k=3. Inspect if the Inventory branch contains all relevant records; write a reason for any extra hit.

**Evidence to verify:** Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.

### Q15: How should a hub handle late trucks and overlapping dock appointments?

**Labeled evidence:** LOG-008, LOG-015. **Exercise:** Compare vector, keyword, tree and hybrid for this query at k=3. Inspect if the Transport branch contains all relevant records; write a reason for any extra hit.

**Evidence to verify:** Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips.
