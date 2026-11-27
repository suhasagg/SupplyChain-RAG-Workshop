# Module 6 Exercises: Agentic RAG

## How to work through this module
Run the demo first, predict the result, then execute the snippets from the repository root. For module 6 tool imports, use `cd modules/6_agentic_rag` first. Each exercise has a runnable starting point, an acceptance condition and debugging advice. The offline solutions are in `solutions.py`; the optional live examples require a configured environment and incur provider usage.

## Exercise 1: Run the Demo and Observe (Easy)

**Objective.** Inspect tool traces and predict each tool before reading results.

**Starter code**
```python
from experiments import run_6
for row in run_6()["cases"]:print(row["query"],row["actual_tools"])
```

**Acceptance criteria.** Seven expected tool sequences evaluated.

**Debugging and interpretation.** Rule-based accuracy is not LLM tool-choice accuracy.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 2: Test Different Queries (Easy)

**Objective.** Try an exact shipment, an explanation, a category list and a count.

**Starter code**
```python
from tools import OfflineAgent
a=OfflineAgent()
for q in ("Find SHP-1002","How to handle damaged cartons?","List critical Cold Chain records","How many records?"):print(a.run(q))
```

**Acceptance criteria.** Lookup, search, filter and statistics respectively.

**Debugging and interpretation.** Ask from module 6 directory or add it to PYTHONPATH for direct imports.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 3: Improve Tool Descriptions (Easy)

**Objective.** Write precise names, descriptions and typed inputs; test ambiguous requests.

**Starter code**
```python
from tools import LogisticsTools
t=LogisticsTools();print(t.lookup_shipment("SHP-1002"));print(t.statistics())
```

**Acceptance criteria.** Exact lookup differs from corpus counts.

**Debugging and interpretation.** Descriptions do not change deterministic offline routing; live tool descriptions affect model choice and must be evaluated.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 4: Add Priority Support (Easy)

**Objective.** Extend a retrieval tool with a validated priority filter.

**Starter code**
```python
from tools import LogisticsTools
t=LogisticsTools();print(t.filter_records(category="Cold Chain",priority="Critical"))
```

**Acceptance criteria.** Only Critical Cold Chain records; no writes.

**Debugging and interpretation.** Use an enum and reject unsupported priorities in an actual model tool schema.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 5: Multi-Step Queries (Medium)

**Objective.** Find a shipment and explain related controls; examine sequence and sources.

**Starter code**
```python
from tools import OfflineAgent
print(OfflineAgent().run("Find SHP-1002 and explain the cold chain issue"))
```

**Acceptance criteria.** Lookup followed by search.

**Debugging and interpretation.** Related records are precedents, not claims about the target shipment.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 6: Custom Agent Prompt (Medium)

**Objective.** Specify read-only scope, source citations and tool selection guidance; compare live traces.

**Starter code**
```python
from live import run_live_agent
print(run_live_agent("Find SHP-1002 and explain the issue"))
```

**Acceptance criteria.** A live model may choose one or more tools; do not hardcode its expected final wording.

**Debugging and interpretation.** Tool permissions must be enforced in code, not just in the prompt.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 7: Interactive Conversation Loop (Medium)

**Objective.** Create an agent once and reuse its session; stop cleanly on exit.

**Starter code**
```python
from tools import OfflineAgent
a=OfflineAgent()
while True:
 q=input("logistics> ")
 if q.lower() in {"quit","exit"}:break
 print(a.run(q,session_id="local"))
```

**Acceptance criteria.** Exact references can carry across turns.

**Debugging and interpretation.** This is a local loop, not authenticated multi-user memory; do not expose it as a production server.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Exercise 8: Error Handling (Medium)

**Objective.** Test missing IDs, invalid formats and zero tool budget.

**Starter code**
```python
from tools import LogisticsTools,OfflineAgent
print(LogisticsTools().lookup_shipment("SHP-9999"))
print(OfflineAgent(0).run("How many records?"))
```

**Acceptance criteria.** Empty lookup and explicit budget-exceeded status.

**Debugging and interpretation.** Do not invent alternate IDs or silently retry indefinitely.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Bonus: Conversation with Memory (Challenge)

**Objective.** Compare same-session follow-up and isolated session.

**Starter code**
```python
from tools import OfflineAgent
a=OfflineAgent();a.run("Find SHP-1002","A")
print(a.run("What about that shipment?","A"));print(a.run("What about that shipment?","B"))
```

**Acceptance criteria.** A can reuse exact reference; B cannot.

**Debugging and interpretation.** An in-memory demonstration is not a cross-tenant security proof; bind session to trusted identity.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Bonus: Agent Evaluation (Challenge)

**Objective.** Add ambiguous and multi-intent queries to the expected tool list; report routing and completeness separately.

**Starter code**
```python
from experiments import run_6
d=run_6();print(d["tool_accuracy"],d["cross_session_tools"])
```

**Acceptance criteria.** Current seven-case deterministic accuracy; additional cases may expose routing gaps.

**Debugging and interpretation.** Score tool order, argument correctness, result coverage, budget adherence and final answer quality independently.

**Analysis to record.** Write the exact command, input, configuration, observed output, expected evidence or behavior, and whether the result matched. Save failing cases with their query or source ID. If you change a parameter, hold all other settings constant.

## Quick Reference

```bash
python modules/6_agentic_rag/demo.py
python modules/6_agentic_rag/solutions.py
# Optional: install full requirements and configure .env first
python modules/6_agentic_rag/demo.py --live
```

## Key Concepts Summary
- **Run the Demo and Observe:** Seven expected tool sequences evaluated.
- **Test Different Queries:** Lookup, search, filter and statistics respectively.
- **Improve Tool Descriptions:** Exact lookup differs from corpus counts.
- **Add Priority Support:** Only Critical Cold Chain records; no writes.
- **Multi-Step Queries:** Lookup followed by search.
- **Custom Agent Prompt:** A live model may choose one or more tools; do not hardcode its expected final wording.
- **Interactive Conversation Loop:** Exact references can carry across turns.
- **Error Handling:** Empty lookup and explicit budget-exceeded status.
- **Conversation with Memory:** A can reuse exact reference; B cannot.
- **Agent Evaluation:** Current seven-case deterministic accuracy; additional cases may expose routing gaps.

## Next Steps
Inspect the generated JSON analysis and explain one measured trade-off in your own words. Run the next module only after reproducing the baseline. Do not treat synthetic benchmark results or an untested live example as deployment certification.

## Additional practical analysis worksheet
Use the following cases to practice diagnosis and record your own results before reading the saved solution. The labeled IDs are provided so you can distinguish evidence coverage from a plausible answer.

### Q01: What should planning do when a container misses its ocean vessel cutoff?

**Labeled evidence:** LOG-001. **Exercise:** Compare semantic retrieval of this historical question to exact lookup of SHP-1001. Add a follow-up or filter and predict the expected tool sequence.

**Evidence to verify:** Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning.

### Q03: How do we resolve a physical count discrepancy from queued mobile picks?

**Labeled evidence:** LOG-003. **Exercise:** Compare semantic retrieval of this historical question to exact lookup of SHP-1003. Add a follow-up or filter and predict the expected tool sequence.

**Evidence to verify:** Reconcile queued scans; recount the bin with two operators and post an approved inventory adjustment.

### Q05: The import broker reports different tariff codes on invoice and entry. How should it be resolved?

**Labeled evidence:** LOG-005. **Exercise:** Compare semantic retrieval of this historical question to exact lookup of SHP-1005. Add a follow-up or filter and predict the expected tool sequence.

**Evidence to verify:** Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission.

### Q07: How do we correct demand forecast bias after a promotion?

**Labeled evidence:** LOG-007. **Exercise:** Compare semantic retrieval of this historical question to exact lookup of SHP-1007. Add a follow-up or filter and predict the expected tool sequence.

**Evidence to verify:** Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.

### Q09: How can warehouse prevent picking the wrong look-alike variant?

**Labeled evidence:** LOG-009. **Exercise:** Compare semantic retrieval of this historical question to exact lookup of SHP-1009. Add a follow-up or filter and predict the expected tool sequence.

**Evidence to verify:** Enforce item barcode verification; separate look-alike SKUs and conduct targeted picker training.

### Q11: What controls address temperature excursions and reefer power interruption during handoff?

**Labeled evidence:** LOG-002, LOG-011. **Exercise:** Compare semantic retrieval of this historical question to exact lookup of SHP-1002. Add a follow-up or filter and predict the expected tool sequence.

**Evidence to verify:** Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.

### Q13: How can we manage low stock from lead-time increases and forecast bias?

**Labeled evidence:** LOG-007, LOG-013. **Exercise:** Compare semantic retrieval of this historical question to exact lookup of SHP-1007. Add a follow-up or filter and predict the expected tool sequence.

**Evidence to verify:** Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.

### Q15: How should a hub handle late trucks and overlapping dock appointments?

**Labeled evidence:** LOG-008, LOG-015. **Exercise:** Compare semantic retrieval of this historical question to exact lookup of SHP-1008. Add a follow-up or filter and predict the expected tool sequence.

**Evidence to verify:** Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips.
