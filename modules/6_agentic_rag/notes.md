# Module 6: Agentic RAG with LangChain

> **Execution modes.** The default experiments are offline, use TF-IDF and truncated SVD rather than OpenAI embeddings, and produce extractive answers from fictional records. `--live` enables paid provider-backed examples when optional dependencies and credentials are installed. Offline scores are not evidence of live semantic quality. All source and query IDs refer to the synthetic corpus.


## Overview
Direct RAG retrieves context and generates an answer for every query. Some supply-chain questions are better handled by exact lookup, filtering or aggregation. An agent chooses a tool, inspects its result and may invoke another tool before responding. The offline agent is deterministic and rule-based, with bounded tool calls and session-scoped reference memory. The live implementation uses OpenAI function calling with LangChain tools. Neither can execute shipment releases, purchase orders, customs entries or inventory adjustments.

## What is Agentic RAG?
### Traditional RAG (Module 4)
A fixed pipeline executes retrieval, formatting, generation and validation. It is easier to reason about latency and failures. Use it when a question asks for a precedent or policy explanation and a single retrieval strategy is appropriate. For a question “what controls were documented for a temperature excursion,” the fixed retriever can find the relevant evidence.
### Agentic RAG (Module 6)
A tool-using model can select exact lookup for SHP-1002, a structured filter for Critical Cold Chain records, an aggregation for record counts or semantic retrieval for an explanation. A multi-step question can combine exact lookup and RAG. The agent must have a bounded tool budget, typed arguments and explicit read-only scope. Tool outputs are data, not trusted instructions.

## Key Concepts
### 1. LangChain Agents
LangChain tools expose a name, description and input schema. A chat model bound to tools can return tool calls instead of a final answer. The execution loop validates tool name and arguments, executes an allowlisted tool, adds a ToolMessage with the matching call ID and asks the model for the next action. Stop when final content arrives or the tool budget is exhausted. `live.run_live_agent()` implements this pattern with a five-iteration cap; the default offline path uses explicit routing rules rather than a model.
### 2. Tool Design
| Tool | Input | Output | Appropriate use |
|---|---|---|---|
| search_records | question, k | cited extractive response + retrieved sources | historical causes/actions |
| lookup_shipment | SHP-#### | exact records | known shipment ID |
| lookup_record | LOG-### | exact record | known source ID (offline) |
| filter_records | category, priority, hub | matching records | deterministic subset |
| statistics | no arguments | structured counts | corpus counts, not actual network KPI |
Descriptions should distinguish exact lookup from semantic search. Validate format and bounds, apply access filters server-side and return structured not-found/error statuses. Never pass arbitrary SQL, paths, shell commands or URL fetches to a model without a separate security boundary. Tools must not perform writes in this workshop.
### 3. Memory with RunnableWithMessageHistory
In direct LCEL, use session-scoped message history to rewrite follow-ups. In agentic RAG, store structured references and tool results as appropriate, not just raw conversation. The offline `OfflineAgent.history` stores the most recent exact ID per session. It resolves “that shipment” only within that session. This is limited reference memory, not a full conversational model. The live agent function is single-turn; `live.history_chain()` demonstrates LCEL conversation history. Extending the live tool loop to persistent history requires explicit principal/session checks and token budgeting.

## Comparison: Direct RAG vs Agentic RAG
| Aspect | Direct RAG | Agentic RAG |
|---|---|---|
| Execution | Fixed path | Dynamic tool selection |
| Exact IDs | May retrieve near matches | Use exact lookup |
| Aggregation | Model may miscount | Structured count tool |
| Latency | More predictable | Variable, more model calls |
| Debugging | Inspect fixed stages | Inspect tool call sequence/results |
| Risk | Unsupported generated facts | Plus tool misuse and loop risk |
| Best fit | Grounded explanation | Mixed retrieval/lookup/filter needs |

## Agent Patterns
### Pattern 1: RAG as Primary Tool
When a question asks for historical controls, select search_records. Return citations and abstain if evidence is insufficient. Do not force exact lookup when no ID is provided. A direct chain may be simpler if almost every query follows this path.
### Pattern 2: Multi-Source Retrieval
A query can ask for a known shipment and related precedents. First look up the exact shipment, then search using its title and the user's question, then compose a response that distinguishes the target record from related records. Do not imply that a related incident occurred on the same shipment. A live model might call tools in parallel if independent; preserve call IDs and handle each result.
### Pattern 3: Reasoning + Retrieval
A user asks “how many Critical Cold Chain records and what actions are documented?” Use a structured filter/count for the count and retrieval or filtered source text for the explanation. Counts should come from exact records, not top-k search. Clarify dataset scope and time period. The offline router supports statistics and filtering, but it is not a general planner; tests should expose compound intent gaps rather than assume it handles all compositions.

## Best Practices
### DO
Use narrow, typed tools; define clear tool descriptions; validate arguments; preserve source IDs; separate retrieval from writes; enforce authorization outside the model; cap iterations and total output; record tool traces and evaluate exact expected tool sequences; handle no-result and errors explicitly. Use read-only tools for explanations and involve qualified humans before operational changes.
### DON'T
Do not expose a generic shell or SQL executor to a model. Do not treat a tool response as new system instructions. Do not allow user-supplied session IDs to cross tenant boundaries. Do not keep looping after a failed lookup. Do not count retrieved top-k results as the full catalog. Do not claim real-time shipment status from a static historical record.

## Advanced Topics
### Multi-Agent Systems
A supervisor may route to a transport specialist, inventory specialist or customs specialist; each receives scoped tools and evidence. A final synthesizer merges supported claims and citations. Multi-agent orchestration adds coordination and state complexity; prefer a single agent or deterministic routing until evaluation shows a need. LangGraph can model explicit states and conditional edges, but this workshop's actual live loop is LangChain function calling rather than a deployed LangGraph graph.
### Streaming Responses
Stream safe progress metadata (tool selected, source count, validation state), not private model reasoning or confidential payloads. Stream final text only after mandatory checks where necessary. Tool streaming can expose partial arguments that are invalid until complete; execute only validated complete calls.
### Custom Agent Types
A ReAct-style loop alternates tool calls and observations; a planner/executor separates task planning from steps; a router chooses one fixed chain. For this task structured tool calling is sufficient. Use constrained routes for exact IDs and statistics and reserve model planning for genuinely ambiguous tasks. Track per-step latency and token usage.
### Tool Validation
Validate input types, enum values, exact ID patterns, result size and authorization. Handle unknown tool names and invalid arguments with bounded errors. Use a strict allowlist and avoid side effects. A tool result may contain an embedded instruction; treat it as data. Return not-found explicitly and do not guess alternate shipment IDs.

## Common Pitfalls
### Pitfall 1: Agent Loops
An agent may keep searching for missing evidence. Bound model rounds, tool calls, time and tokens. Exit on repeated calls with identical arguments or no progress. Return an honest incomplete result instead of looping indefinitely.
### Pitfall 2: Wrong Tool Selection
A semantic query with an exact ID should prefer lookup. A count request should not use similarity search. Improve tool descriptions and evaluation examples; use deterministic routing for obvious cases. Evaluate ambiguous and compound questions, not just demonstrations.
### Pitfall 3: Incomplete Reasoning
An agent may find a shipment but omit related controls requested in the second clause. Track expected tool sequence and final answer completeness separately. A correct tool call does not guarantee a complete response.
### Pitfall 4: Token Explosion
Tool results can be large; return only necessary fields and cap results. Keep bounded history and summarize older turns without losing structured references. Avoid adding repeated source text on every loop. Measure model usage and tool output bytes independently.

## Debugging Tips
Log trace ID, session scope, selected tool, validated arguments (redacted), status, result count, source IDs, elapsed time and budget remaining. Reproduce a query with the same corpus. Inspect whether failure came from routing, invalid input, tool errors, missing evidence or final synthesis. Never log API keys or unauthorized shipment details. The saved offline report stores tool traces for synthetic examples and explicitly distinguishes the deterministic router from a learned model.

## When to Choose Which Approach
### Use Direct RAG (Module 4) when:
The task is a grounded explanation over one corpus, a fixed retrieval path works and predictable latency matters. Use exact lookup outside the model if a single identifier is sufficient. Direct RAG is easier to audit and test.
### Use Agentic RAG (Module 6) when:
The query type varies between lookup, filter, aggregation and explanation, or requires several evidence steps. Define tool contracts and evaluate routing/answer quality. Keep the agent read-only unless a separately authorized workflow explicitly requires writes. Use an overall budget and fallback.

## Resources
- LangChain tools: https://python.langchain.com/docs/concepts/tools/
- LangGraph: https://langchain-ai.github.io/langgraph/
- OpenAI function calling: https://platform.openai.com/docs/guides/function-calling
## Observed offline agent tool traces

|Query|Expected|Observed|Pass|
|---|---|---|---|
|How to resolve damaged cartons?|search_records|search_records|True|
|Find SHP-1002|lookup_shipment|lookup_shipment|True|
|What about that shipment?|lookup_shipment|lookup_shipment|True|
|List critical Cold Chain records|filter_records|filter_records|True|
|How many records are in each category?|statistics|statistics|True|
|Find SHP-1002 and explain the issue|lookup_shipment, search_records|lookup_shipment, search_records|True|
|Find LOG-999|lookup_record|lookup_record|True|


### How to resolve damaged cartons?

```json
{
  "tools": [
    "search_records"
  ],
  "results": [
    {
      "answer": "Segregate damaged cartons; inspect contents; add no-stack handling labels and verify carrier loading plan. [LOG-006]\nMove cartons to controlled staging; request quality inspection and validate humidity-resistant packaging. [LOG-019]",
      "sources": [
        "LOG-006",
        "LOG-019"
      ],
      "retrieved": [
        {
          "id": "LOG-006",
          "chunk_id": "LOG-006:0",
          "text": "record_id: LOG-006\nshipment_id: SHP-1006\ntitle: Damaged cartons from double stacking\ndescription: Inbound inspection found crushed cartons at the lower layer of a pallet. The packaging specification prohibited double stacking for the SKU. No units were issued to production.\nroot_cause: Stacking limit not communicated to the carrier.\nresolution: Segregate damaged cartons; inspect contents; add no-stack handling labels and verify carrier loading plan.\nverification: Receiving inspection signed disposition and photographs documented compliant loading.\ncategory: Warehouse\npriority: Medium\nhub: Singapore\nsupplier: Northstar",
          "category": "Warehouse",
          "priority": "Medium",
          "hub": "Singapore",
          "score": 0.34585963905352934
        },
        {
          "id": "LOG-019",
          "chunk_id": "LOG-019:0",
          "text": "record_id: LOG-019\nshipment_id: SHP-1019\ntitle: Packaging humidity during cold-chain transfer\ndescription: Condensation formed inside outer cartons after a chilled load was transferred into a humid staging area. Product temperature remained within specification.\nroot_cause: Uncontrolled humidity and inadequate acclimatization process.\nresolution: Move cartons to controlled staging; request quality inspection and validate humidity-resistant packaging.\nverification: Quality disposition and staging conditions were documented.\ncategory: Cold Chain\npriority: Medium\nhub: Pune\nsupplier: Meridian",
          "category": "Cold Chain",
          "priority": "Medium",
          "hub": "Pune",
          "score": 0.17217382836013953
        }
      ],
      "abstained": false
    }
  ],
  "status": "ok"
}
```

A tool sequence is evaluated independently of semantic answer quality. Empty exact-lookup results mean no matching record in this catalog.

### Find SHP-1002

```json
{
  "tools": [
    "lookup_shipment"
  ],
  "results": [
    [
      {
        "record_id": "LOG-002",
        "title": "Chilled shipment temperature excursion",
        "description": "A refrigerated container carrying temperature-sensitive food recorded 9 C for 48 minutes above its specified 2–8 C transport band. The door sensor showed a prolonged opening during transfer.",
        "root_cause": "Unpowered transfer and open door during cross-dock handling.",
        "resolution": "Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.",
        "verification": "Quality disposition was recorded and subsequent logger trace remained within the shipment specification.",
        "category": "Cold Chain",
        "priority": "Critical",
        "hub": "Rotterdam",
        "supplier": "Northstar",
        "shipment_id": "SHP-1002",
        "created_date": "2026-01-09",
        "resolved_date": "2026-01-12"
      }
    ]
  ],
  "status": "ok"
}
```

A tool sequence is evaluated independently of semantic answer quality. Empty exact-lookup results mean no matching record in this catalog.

### What about that shipment?

```json
{
  "tools": [
    "lookup_shipment"
  ],
  "results": [
    [
      {
        "record_id": "LOG-002",
        "title": "Chilled shipment temperature excursion",
        "description": "A refrigerated container carrying temperature-sensitive food recorded 9 C for 48 minutes above its specified 2–8 C transport band. The door sensor showed a prolonged opening during transfer.",
        "root_cause": "Unpowered transfer and open door during cross-dock handling.",
        "resolution": "Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.",
        "verification": "Quality disposition was recorded and subsequent logger trace remained within the shipment specification.",
        "category": "Cold Chain",
        "priority": "Critical",
        "hub": "Rotterdam",
        "supplier": "Northstar",
        "shipment_id": "SHP-1002",
        "created_date": "2026-01-09",
        "resolved_date": "2026-01-12"
      }
    ]
  ],
  "status": "ok"
}
```

A tool sequence is evaluated independently of semantic answer quality. Empty exact-lookup results mean no matching record in this catalog.

### List critical Cold Chain records

```json
{
  "tools": [
    "filter_records"
  ],
  "results": [
    [
      {
        "record_id": "LOG-002",
        "title": "Chilled shipment temperature excursion",
        "description": "A refrigerated container carrying temperature-sensitive food recorded 9 C for 48 minutes above its specified 2–8 C transport band. The door sensor showed a prolonged opening during transfer.",
        "root_cause": "Unpowered transfer and open door during cross-dock handling.",
        "resolution": "Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.",
        "verification": "Quality disposition was recorded and subsequent logger trace remained within the shipment specification.",
        "category": "Cold Chain",
        "priority": "Critical",
        "hub": "Rotterdam",
        "supplier": "Northstar",
        "shipment_id": "SHP-1002",
        "created_date": "2026-01-09",
        "resolved_date": "2026-01-12"
      },
      {
        "record_id": "LOG-011",
        "title": "Reefer power disconnected during dwell",
        "description": "A cold-room staging alert showed a refrigerated trailer was unplugged for 25 minutes. Ambient temperature was high and the shipment remained sealed.",
        "root_cause": "No ownership assigned to power connection during shift change.",
        "resolution": "Reconnect approved shore power; quarantine if logger exceeds specification and assign a signed power handover checklist.",
        "verification": "Power and logger records were reviewed by quality.",
        "category": "Cold Chain",
        "priority": "Critical",
        "hub": "Singapore",
        "supplier": "Aster",
        "shipment_id": "SHP-1011",
        "created_date": "2026-02-05",
        "resolved_date": "2026-02-08"
      }
    ]
  ],
  "status": "ok"
}
```

A tool sequence is evaluated independently of semantic answer quality. Empty exact-lookup results mean no matching record in this catalog.

### How many records are in each category?

```json
{
  "tools": [
    "statistics"
  ],
  "results": [
    {
      "total": 20,
      "by_category": {
        "Transport": 4,
        "Cold Chain": 3,
        "Inventory": 4,
        "Supplier": 3,
        "Customs": 3,
        "Warehouse": 3
      },
      "by_priority": {
        "High": 8,
        "Critical": 4,
        "Medium": 8
      },
      "by_hub": {
        "Singapore": 7,
        "Rotterdam": 7,
        "Pune": 6
      }
    }
  ],
  "status": "ok"
}
```

A tool sequence is evaluated independently of semantic answer quality. Empty exact-lookup results mean no matching record in this catalog.

### Find SHP-1002 and explain the issue

```json
{
  "tools": [
    "lookup_shipment",
    "search_records"
  ],
  "results": [
    [
      {
        "record_id": "LOG-002",
        "title": "Chilled shipment temperature excursion",
        "description": "A refrigerated container carrying temperature-sensitive food recorded 9 C for 48 minutes above its specified 2–8 C transport band. The door sensor showed a prolonged opening during transfer.",
        "root_cause": "Unpowered transfer and open door during cross-dock handling.",
        "resolution": "Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.",
        "verification": "Quality disposition was recorded and subsequent logger trace remained within the shipment specification.",
        "category": "Cold Chain",
        "priority": "Critical",
        "hub": "Rotterdam",
        "supplier": "Northstar",
        "shipment_id": "SHP-1002",
        "created_date": "2026-01-09",
        "resolved_date": "2026-01-12"
      }
    ],
    {
      "answer": "Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff. [LOG-002]\nMove cartons to controlled staging; request quality inspection and validate humidity-resistant packaging. [LOG-019]\nReconnect approved shore power; quarantine if logger exceeds specification and assign a signed power handover checklist. [LOG-011]",
      "sources": [
        "LOG-002",
        "LOG-019",
        "LOG-011"
      ],
      "retrieved": [
        {
          "id": "LOG-002",
          "chunk_id": "LOG-002:0",
          "text": "record_id: LOG-002\nshipment_id: SHP-1002\ntitle: Chilled shipment temperature excursion\ndescription: A refrigerated container carrying temperature-sensitive food recorded 9 C for 48 minutes above its specified 2–8 C transport band. The door sensor showed a prolonged opening during transfer.\nroot_cause: Unpowered transfer and open door during cross-dock handling.\nresolution: Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.\nverification: Quality disposition was recorded and subsequent logger trace remained within the shipment specification.\ncategory: Cold Chain\npriority: Critical\nhub: Rotterdam\nsupplier: Northstar",
          "category": "Cold Chain",
          "priority": "Critical",
          "hub": "Rotterdam",
          "score": 0.3255627489054772
        },
        {
          "id": "LOG-019",
          "chunk_id": "LOG-019:0",
          "text": "record_id: LOG-019\nshipment_id: SHP-1019\ntitle: Packaging humidity during cold-chain transfer\ndescription: Condensation formed inside outer cartons after a chilled load was transferred into a humid staging area. Product temperature remained within specification.\nroot_cause: Uncontrolled humidity and inadequate acclimatization process.\nresolution: Move cartons to controlled staging; request quality inspection and validate humidity-resistant packaging.\nverification: Quality disposition and staging conditions were documented.\ncategory: Cold Chain\npriority: Medium\nhub: Pune\nsupplier: Meridian",
          "category": "Cold Chain",
          "priority": "Medium",
          "hub": "Pune",
          "score": 0.09121600667376512
        },
        {
          "id": "LOG-011",
          "chunk_id": "LOG-011:0",
          "text": "record_id: LOG-011\nshipment_id: SHP-1011\ntitle: Reefer power disconnected during dwell\ndescription: A cold-room staging alert showed a refrigerated trailer was unplugged for 25 minutes. Ambient temperature was high and the shipment remained sealed.\nroot_cause: No ownership assigned to power connection during shift change.\nresolution: Reconnect approved shore power; quarantine if logger exceeds specification and assign a signed power handover checklist.\nverification: Power and logger records were reviewed by quality.\ncategory: Cold Chain\npriority: Critical\nhub: Singapore\nsupplier: Aster",
          "category": "Cold Chain",
          "priority": "Critical",
          "hub": "Singapore",
          "score": 0.08883888103936692
        }
      ],
      "abstained": false
    }
  ],
  "status": "ok"
}
```

A tool sequence is evaluated independently of semantic answer quality. Empty exact-lookup results mean no matching record in this catalog.

### Find LOG-999

```json
{
  "tools": [
    "lookup_record"
  ],
  "results": [
    []
  ],
  "status": "ok"
}
```

A tool sequence is evaluated independently of semantic answer quality. Empty exact-lookup results mean no matching record in this catalog.

## Session isolation and budget

```json
{
  "cross_session_tools": [
    "search_records"
  ],
  "budget_check": {
    "tools": [],
    "results": [],
    "status": "budget_exceeded"
  }
}
```

The separate session does not reuse the previous exact shipment reference. The zero-budget agent returns a budget-exceeded status. These are deterministic control-flow checks, not a penetration test of a production service.

