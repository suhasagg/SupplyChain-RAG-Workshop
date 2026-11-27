# Module 4 Exercises: RAG Pipeline

## How to work through this module
Run the demo first, predict the result, then execute the snippets from the repository root. For module 6 tool imports, use `cd modules/6_agentic_rag` first. Each exercise has a runnable starting point, an acceptance condition and debugging advice. The offline solutions are in `solutions.py`; the optional live examples require a configured environment and incur provider usage.

## Exercise 1: Modify the Prompt Template (Easy)

**Objective.** Write explicit source-only rules and a missing-evidence fallback. Compare a weak prompt to the stronger one in live mode only.

**Starter code**
```python
from live import prompt
p=prompt()
print(p.invoke({"context":"[LOG-010] Hold the batch pending certificate.","question":"Can we release it?"}).to_messages())
```

**Acceptance criteria.** Prompt contains evidence, rules and question as separate messages. No model call needed to render.

**Debugging and interpretation.** Prompt cannot authorize release; validate output independently. Keep evidence untrusted.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 2: Adjust Retrieval Parameters (Easy)

**Objective.** Compare similarity, MMR and k values for temperature controls.

**Starter code**
```python
from workshop import Search,answer
s=Search()
for k in (1,3,5):print(k,answer("temperature excursion and reefer power",s,k,mmr=True))
```

**Acceptance criteria.** Compare source coverage and redundant records.

**Debugging and interpretation.** Do not infer semantic quality from MMR diversity alone.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 3: Implement Citation Formatting (Easy)

**Objective.** Format each candidate with its record ID and text; inspect source labels.

**Starter code**
```python
from workshop import Search
hits=Search().rank("missing certificate",3)
context="\n\n".join(f"[{h['id']}] {h['text']}" for h in hits)
print(context)
```

**Acceptance criteria.** Every evidence segment is labeled.

**Debugging and interpretation.** A valid ID does not prove support; inspect cited text against each claim.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 4: Build a Fallback System (Easy)

**Objective.** Run no-evidence and hard-negative queries with a threshold.

**Starter code**
```python
from workshop import Search,answer
s=Search()
for q in ("Neptune orbit","current fuel surcharge for carrier X"):
 print(answer(q,s,threshold=.15))
```

**Acceptance criteria.** The first should abstain; the second is a known possible false answer in the current baseline.

**Debugging and interpretation.** A score gate is insufficient for a related but unsupported question; add evidence-sufficiency checks.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 5: Compare Chain Types (Medium)

**Objective.** Compare stuff, map-reduce, refine and map-rerank extractive demonstrations; design a live evaluation.

**Starter code**
```python
from experiments import run_4
for mode,result in run_4()["response_modes"].items():print(mode,result)
```

**Acceptance criteria.** Map-rerank returns one winning source and can omit required second evidence.

**Debugging and interpretation.** Offline modes are not real LLM map-reduce experiments; use live helpers with explicit budget and semantic judge.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 6: Add Metadata Filtering (Medium)

**Objective.** Filter Cold Chain with priority Critical and compare evidence.

**Starter code**
```python
from workshop import Search,answer
s=Search()
print(answer("temperature logger",s,filters={"category":"Cold Chain","priority":"Critical"}))
```

**Acceptance criteria.** Only eligible sources are used.

**Debugging and interpretation.** Check mandatory access constraints independently of retrieval filters.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 7: Add Streaming Responses (Medium)

**Objective.** Run actual LCEL streaming if provider configured; otherwise iterate offline answer words as a display-only example.

**Starter code**
```python
from live import chain,vector_store
for part in chain(vector_store()).stream("Explain cold-chain power handover"):
 print(part,end="",flush=True)
```

**Acceptance criteria.** Live output arrives incrementally when model/backend supports streaming.

**Debugging and interpretation.** Streaming is not a validation bypass. Record time to first token and total latency separately.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 8: Multi-Turn Conversation (Medium)

**Objective.** Ask about a vessel cutoff then ask a follow-up in the same session; compare a new session.

**Starter code**
```python
from live import history_chain,vector_store
h=history_chain(vector_store());cfg={"configurable":{"session_id":"planner-a"}}
print(h.invoke({"question":"What happened at the vessel cutoff?"},config=cfg))
print(h.invoke({"question":"What should we check next?"},config=cfg))
```

**Acceptance criteria.** Same-session history is available for query rewrite; new session is empty.

**Debugging and interpretation.** The rewrite must preserve entity and constraints. Avoid user-selectable cross-tenant session IDs.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Bonus: Hallucination Detection (Challenge)

**Objective.** Inject a fabricated authorization into an otherwise cited extractive response; test exact-span validation.

**Starter code**
```python
from workshop import Search,answer,load_records
a=answer("missing certificate",Search());allowed={f"{r['resolution']} [{r['record_id']}]" for r in load_records() if r["record_id"] in a["sources"]}
print([line for line in (a["answer"]+"\nRelease is approved.").splitlines() if line not in allowed])
```

**Acceptance criteria.** The fabricated line is flagged.

**Debugging and interpretation.** Exact-span verification cannot judge paraphrased live answers; combine schema, semantic evaluation and review.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Quick Reference

```bash
python modules/4_rag_pipeline/demo.py
python modules/4_rag_pipeline/solutions.py
# Optional: install full requirements and configure .env first
python modules/4_rag_pipeline/demo.py --live
```

## Key Concepts Summary
- **Modify the Prompt Template:** Prompt contains evidence, rules and question as separate messages. No model call needed to render.
- **Adjust Retrieval Parameters:** Compare source coverage and redundant records.
- **Implement Citation Formatting:** Every evidence segment is labeled.
- **Build a Fallback System:** The first should abstain; the second is a known possible false answer in the current baseline.
- **Compare Chain Types:** Map-rerank returns one winning source and can omit required second evidence.
- **Add Metadata Filtering:** Only eligible sources are used.
- **Add Streaming Responses:** Live output arrives incrementally when model/backend supports streaming.
- **Multi-Turn Conversation:** Same-session history is available for query rewrite; new session is empty.
- **Hallucination Detection:** The fabricated line is flagged.

## Next Steps
Inspect the generated JSON analysis and explain one measured trade-off in your own words. Run the next module only after reproducing the baseline. Do not treat synthetic benchmark results or an untested live example as deployment certification.

## Additional practical analysis worksheet
Use the following cases to practice diagnosis and record your own results before reading the saved solution. The labeled IDs are provided so you can distinguish evidence coverage from a plausible answer.

### Q01: What should planning do when a container misses its ocean vessel cutoff?

**Labeled evidence:** LOG-001. **Exercise:** Format the labeled evidence with source IDs and produce a source-only answer. Add a fabricated current operational approval and verify that your validator rejects it.

**Evidence to verify:** Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning.

### Q03: How do we resolve a physical count discrepancy from queued mobile picks?

**Labeled evidence:** LOG-003. **Exercise:** Format the labeled evidence with source IDs and produce a source-only answer. Add a fabricated current operational approval and verify that your validator rejects it.

**Evidence to verify:** Reconcile queued scans; recount the bin with two operators and post an approved inventory adjustment.

### Q05: The import broker reports different tariff codes on invoice and entry. How should it be resolved?

**Labeled evidence:** LOG-005. **Exercise:** Format the labeled evidence with source IDs and produce a source-only answer. Add a fabricated current operational approval and verify that your validator rejects it.

**Evidence to verify:** Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission.

### Q07: How do we correct demand forecast bias after a promotion?

**Labeled evidence:** LOG-007. **Exercise:** Format the labeled evidence with source IDs and produce a source-only answer. Add a fabricated current operational approval and verify that your validator rejects it.

**Evidence to verify:** Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.

### Q09: How can warehouse prevent picking the wrong look-alike variant?

**Labeled evidence:** LOG-009. **Exercise:** Format the labeled evidence with source IDs and produce a source-only answer. Add a fabricated current operational approval and verify that your validator rejects it.

**Evidence to verify:** Enforce item barcode verification; separate look-alike SKUs and conduct targeted picker training.

### Q11: What controls address temperature excursions and reefer power interruption during handoff?

**Labeled evidence:** LOG-002, LOG-011. **Exercise:** Format the labeled evidence with source IDs and produce a source-only answer. Add a fabricated current operational approval and verify that your validator rejects it.

**Evidence to verify:** Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.

### Q13: How can we manage low stock from lead-time increases and forecast bias?

**Labeled evidence:** LOG-007, LOG-013. **Exercise:** Format the labeled evidence with source IDs and produce a source-only answer. Add a fabricated current operational approval and verify that your validator rejects it.

**Evidence to verify:** Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.

### Q15: How should a hub handle late trucks and overlapping dock appointments?

**Labeled evidence:** LOG-008, LOG-015. **Exercise:** Format the labeled evidence with source IDs and produce a source-only answer. Add a fabricated current operational approval and verify that your validator rejects it.

**Evidence to verify:** Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips.

### Optional live response synthesis comparison
```python
from live import vector_store, response_modes
store=vector_store();q="What controls address temperature excursions and reefer power?"
docs=store.similarity_search(q,k=3)
print(response_modes(q,docs))
```
This invokes multiple paid model calls. Compare supported claims, source coverage and relevance across modes; do not infer quality from the amount of generated text.
