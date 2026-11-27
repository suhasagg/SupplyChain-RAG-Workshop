# Module 2 Exercises: Chunking & Vector Stores

## How to work through this module
Run the demo first, predict the result, then execute the snippets from the repository root. For module 6 tool imports, use `cd modules/6_agentic_rag` first. Each exercise has a runnable starting point, an acceptance condition and debugging advice. The offline solutions are in `solutions.py`; the optional live examples require a configured environment and incur provider usage.

## Exercise 1: Change the Chunk Size (Easy)

**Objective.** Build indexes at sizes 180, 350, 550 with overlap 30.

**Starter code**
```python
from workshop import Search
for size in (180,350,550):
 s=Search(size=size,overlap=30);print(size,len(s.docs))
```

**Acceptance criteria.** Larger windows generally produce fewer chunks; IDs link to parents.

**Debugging and interpretation.** Check overlap smaller than size, and note that structure mode ignores target size.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 2: Change the Search Query (Easy)

**Objective.** Find chunks related to missing material certificates and compare with exact source resolution.

**Starter code**
```python
from workshop import Search,answer
s=Search(size=180);print(s.rank("missing material certificate",3));print(answer("missing material certificate",s))
```

**Acceptance criteria.** LOG-010 is the target. A matching child may not contain the entire response, so offline generation expands its parent.

**Debugging and interpretation.** Distinguish chunk score from parent evidence and verify the final citation.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 3: Adjust Number of Results (Easy)

**Objective.** Compare k=1 and 3 for two cold-chain controls.

**Starter code**
```python
from workshop import Search,answer
s=Search(size=350)
for k in (1,3): print(k,answer("temperature excursion and reefer power",s,k))
```

**Acceptance criteria.** Two required parents cannot both fit within k=1.

**Debugging and interpretation.** Deduplicate chunk IDs to parent IDs; use the same splitter for each run.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 4: Try Different Metadata Filters (Easy)

**Objective.** Try Transport, Cold Chain and Customs categories with the same query.

**Starter code**
```python
from workshop import Search
s=Search(size=350)
for c in ("Transport","Cold Chain","Customs"): print(c,s.rank("shipment delay",3,filters={"category":c}))
```

**Acceptance criteria.** Each result belongs to the requested category; categories may not have meaningful evidence for a question.

**Debugging and interpretation.** A valid filter does not guarantee a valid answer. Inspect score threshold and scope.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 5: Compare Chunk Sizes (Medium)

**Objective.** Run the full strategy × size grid and inspect unique-parent metrics.

**Starter code**
```python
from experiments import run_2
for row in run_2()["comparison"]:
 print(row["strategy"],row["size"],row["chunks"],row["recall"],row["estimated_context_words"])
```

**Acceptance criteria.** 12 rows, including fixed, recursive, sentence approximation and structure.

**Debugging and interpretation.** Parent-context words can stay flat when child chunks shrink. Do not describe this as token savings without counting the real context.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 6: Add Similarity Scores to Results (Medium)

**Objective.** Show chunk score, parent ID and text. Compare live backend score conventions if enabled.

**Starter code**
```python
from workshop import Search
for hit in Search(size=350).rank("dock congestion",3):
 print(hit["id"],hit["chunk_id"],hit["score"],hit["text"])
```

**Acceptance criteria.** Scores are cosine-like sparse similarity in default mode; higher is better.

**Debugging and interpretation.** Chroma raw distances may be lower-is-better. Never directly transfer thresholds between them.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 7: Filter by Multiple Conditions (Medium)

**Objective.** Filter Cold Chain and Critical; verify all returned records satisfy both.

**Starter code**
```python
from workshop import Search
hits=Search(size=350).rank("temperature logger",5,filters={"category":"Cold Chain","priority":"Critical"})
assert all(h["category"]=="Cold Chain" and h["priority"]=="Critical" for h in hits)
```

**Acceptance criteria.** Only matching records, possibly fewer than k.

**Debugging and interpretation.** Use AND rather than OR. For live Chroma use a $and filter with explicit expressions.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 8: Save and Load Vector Store (Medium)

**Objective.** Persist the approved JSON corpus and reconstruct identical offline rankings.

**Starter code**
```python
from pathlib import Path
from tempfile import TemporaryDirectory
from workshop import Search
import json
s=Search(size=350)
with TemporaryDirectory() as d:
 p=Path(d)/"records.json";s.persist(p)
 rebuilt=Search(json.loads(p.read_text()),size=350)
 assert rebuilt.rank("inventory discrepancy")==s.rank("inventory discrepancy")
```

**Acceptance criteria.** Same ranks and metadata after rebuild.

**Debugging and interpretation.** This is corpus persistence plus index reconstruction, not saved vector DB loading. For Chroma use an explicitly named collection and matching embedding config.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Bonus: Semantic vs Fixed Chunking (Challenge)

**Objective.** Compare fixed and sentence-boundary chunks, then optionally run the embedding-based SemanticChunker.

**Starter code**
```python
from workshop import chunks,text,load_records
s=text(load_records()[1])
for m in ("fixed","semantic","structure"): print(m,chunks(s,180,30,m))
```

**Acceptance criteria.** Compare where observation, cause and response split.

**Debugging and interpretation.** Offline semantic is sentence packing, not embedding semantics; live SemanticChunker requires API access.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Quick Reference

```bash
python modules/2_chunking/demo.py
python modules/2_chunking/solutions.py
# Optional: install full requirements and configure .env first
python modules/2_chunking/demo.py --live
```

## Key Concepts Summary
- **Change the Chunk Size:** Larger windows generally produce fewer chunks; IDs link to parents.
- **Change the Search Query:** LOG-010 is the target. A matching child may not contain the entire response, so offline generation expands its parent.
- **Adjust Number of Results:** Two required parents cannot both fit within k=1.
- **Try Different Metadata Filters:** Each result belongs to the requested category; categories may not have meaningful evidence for a question.
- **Compare Chunk Sizes:** 12 rows, including fixed, recursive, sentence approximation and structure.
- **Add Similarity Scores to Results:** Scores are cosine-like sparse similarity in default mode; higher is better.
- **Filter by Multiple Conditions:** Only matching records, possibly fewer than k.
- **Save and Load Vector Store:** Same ranks and metadata after rebuild.
- **Semantic vs Fixed Chunking:** Compare where observation, cause and response split.

## Next Steps
Inspect the generated JSON analysis and explain one measured trade-off in your own words. Run the next module only after reproducing the baseline. Do not treat synthetic benchmark results or an untested live example as deployment certification.

## Additional practical analysis worksheet
Use the following cases to practice diagnosis and record your own results before reading the saved solution. The labeled IDs are provided so you can distinguish evidence coverage from a plausible answer.

### Q01: What should planning do when a container misses its ocean vessel cutoff?

**Labeled evidence:** LOG-001. **Exercise:** Split the LOG-001 report at 180 and 550 characters; identify which child includes the corrective action and whether retrieval returns that child. Compare expanded parent evidence.

**Evidence to verify:** Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning.

### Q03: How do we resolve a physical count discrepancy from queued mobile picks?

**Labeled evidence:** LOG-003. **Exercise:** Split the LOG-003 report at 180 and 550 characters; identify which child includes the corrective action and whether retrieval returns that child. Compare expanded parent evidence.

**Evidence to verify:** Reconcile queued scans; recount the bin with two operators and post an approved inventory adjustment.

### Q05: The import broker reports different tariff codes on invoice and entry. How should it be resolved?

**Labeled evidence:** LOG-005. **Exercise:** Split the LOG-005 report at 180 and 550 characters; identify which child includes the corrective action and whether retrieval returns that child. Compare expanded parent evidence.

**Evidence to verify:** Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission.

### Q07: How do we correct demand forecast bias after a promotion?

**Labeled evidence:** LOG-007. **Exercise:** Split the LOG-007 report at 180 and 550 characters; identify which child includes the corrective action and whether retrieval returns that child. Compare expanded parent evidence.

**Evidence to verify:** Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.

### Q09: How can warehouse prevent picking the wrong look-alike variant?

**Labeled evidence:** LOG-009. **Exercise:** Split the LOG-009 report at 180 and 550 characters; identify which child includes the corrective action and whether retrieval returns that child. Compare expanded parent evidence.

**Evidence to verify:** Enforce item barcode verification; separate look-alike SKUs and conduct targeted picker training.

### Q11: What controls address temperature excursions and reefer power interruption during handoff?

**Labeled evidence:** LOG-002, LOG-011. **Exercise:** Split the LOG-002 report at 180 and 550 characters; identify which child includes the corrective action and whether retrieval returns that child. Compare expanded parent evidence.

**Evidence to verify:** Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.

### Q13: How can we manage low stock from lead-time increases and forecast bias?

**Labeled evidence:** LOG-007, LOG-013. **Exercise:** Split the LOG-007 report at 180 and 550 characters; identify which child includes the corrective action and whether retrieval returns that child. Compare expanded parent evidence.

**Evidence to verify:** Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.

### Q15: How should a hub handle late trucks and overlapping dock appointments?

**Labeled evidence:** LOG-008, LOG-015. **Exercise:** Split the LOG-008 report at 180 and 550 characters; identify which child includes the corrective action and whether retrieval returns that child. Compare expanded parent evidence.

**Evidence to verify:** Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips.
