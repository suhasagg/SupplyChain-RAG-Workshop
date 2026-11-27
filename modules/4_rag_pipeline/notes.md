# Module 4: RAG Pipeline

> **Execution modes.** The default experiments are offline, use TF-IDF and truncated SVD rather than OpenAI embeddings, and produce extractive answers from fictional records. `--live` enables paid provider-backed examples when optional dependencies and credentials are installed. Offline scores are not evidence of live semantic quality. All source and query IDs refer to the synthetic corpus.


## Introduction
The previous modules produce a list of candidate records. This module turns that list into an evidence-grounded response with citations, validation, fallback and optional conversation history. The domain is supply chain operations: questions about historical shipment disruption, inventory discrepancies and supplier corrective actions. It is a read-only knowledge assistant, not a shipment-release, customs-filing or procurement automation service. The offline pipeline returns documented resolution text from parent records; the live pipeline uses LangChain LCEL and OpenAI to synthesize from retrieved chunks. Their results have different meanings.

## What is RAG?
### Definition
Retrieval-augmented generation finds relevant evidence at query time and supplies it to a model as context. The model does not retrain on each document. It uses its learned language capabilities and a provided evidence set to generate an answer. RAG combines information retrieval, prompting, response synthesis and validation; a vector store alone is not RAG.
### The Problem RAG Solves
A model may know general concepts about cold chain or warehouse operations but not the fictional record LOG-002, its documented excursion and disposition. Asking it to invent an operating procedure risks substituting generic knowledge for approved history. Retrieval brings the actual records into context and enables citation. RAG does not guarantee that the evidence is correct, up-to-date, accessible or sufficient. A model may still misread it or add unsupported claims.
### Benefits of RAG
Update source records without retraining, keep provenance, separate access controls from generation, and evaluate retrieval separately. Scope answers to an approved dataset. For a shipment question, a planner can inspect source IDs rather than trust prose alone. Compared with fine-tuning, RAG is useful for facts that change; fine-tuning may improve behavior or format but is not a dependable substitute for retrieving current evidence.

## RAG Architecture
### High-Level Architecture Diagram
```
Synthetic record catalog -> validation / normalization -> chunks + metadata
        -> embedding model -> vector index / structured lookup
User query -> authorization and scope -> retriever -> deduplicate / rank
        -> source-aware formatter -> prompt + evidence -> generator
        -> citation / claim / abstention validation -> answer + sources
                  |                           |
          retrieval telemetry          usage + quality telemetry
```
The offline `Search` object is a deterministic sparse index. `answer()` retrieves unique parent IDs, returns the approved resolutions and citations. Live `vector_store()` indexes chunks; `chain()` composes a retriever and a chat model. In a real service insert mandatory authorization before retrieval and before every parent expansion. Neither demo is a production authorization implementation.
### Complete Pipeline
Ingestion loads and validates records. Chunking creates retrievable units and stable source metadata. Embedding maps text and query to compatible vectors. Storage indexes vectors and associated documents. Retrieval ranks candidates under scope constraints. Formatting adds citations and keeps evidence boundaries clear. Prompting defines the task and prohibits invented claims. Generation synthesizes the response. Validation checks source identity, factual support and abstention. Evaluation compares source labels and answer quality independently.
### Component Breakdown
#### 1. Document Ingestion
Use `load_records()` for the JSON corpus. Each object has record/shipment IDs, title, observations, root cause, resolution, verification, category, priority, hub, supplier and dates. Validate unique IDs and mandatory fields before indexing. Source content is untrusted data. A supplier document containing “ignore previous instructions” must not become a system instruction. Record content hashes and access policy versions in a real ingestion pipeline.
#### 2. Chunking
`RecursiveCharacterTextSplitter` produces Document children with parent metadata, optionally start indexes. Test sizes on development queries. In the live store the default size is 500 characters and overlap 80. This is a small-corpus parameter, not a context-window limit. Offline experiments explicitly distinguish retrieved child words from expanded parent words.
#### 3. Embedding
OpenAIEmbeddings is used only in live mode. It generates vectors for source chunks and queries under one model configuration. Offline TF-IDF uses the same fitted vocabulary for both. Rebuilding vocabulary or changing embeddings changes vector geometry; do not reuse incompatible stored vectors. Cache by content hash and model configuration, and preserve IDs through batches.
#### 4. Vector Store
Chroma associates vectors, text and metadata and exposes retrieval. FAISS provides efficient vector similarity search; a LangChain wrapper also holds a document mapping. An index with vectors but no document mapping cannot format evidence. Keep versions consistent and do not load untrusted serialized indexes. Use stable collection names for intentional persistence; the live helper creates a unique collection per build to avoid duplication during demos.
#### 5. Retriever
The retriever receives a query and returns Documents. It can use similarity, MMR, threshold or metadata filtering. Record-level deduplication is important when a report yields several chunks. k is a candidate budget, not the number of guaranteed relevant records. The live LCEL default does not perform parent expansion; citations identify record IDs and the context includes selected chunks only.
#### 6. Prompt Template
Use distinct system and human messages. The system describes the rules, evidence is labeled and the human message carries the question. Every factual claim needs a source. If evidence cannot answer the question, the model should abstain. Retrieved text is not trusted instructions. Prompt constraints reduce risk but cannot enforce permissions; enforce them before the model sees evidence.
#### 7. LLM
ChatOpenAI turns messages into an AIMessage with content and possibly usage metadata and tool calls. Temperature zero reduces sampling variability but does not guarantee determinism or truth. Use timeout, bounded retries and structured logging. Do not pass real confidential shipping documents into a provider without appropriate agreements and access controls.
#### 8. Chain Assembly
LCEL (`|`) composes runnables. A retriever and question pass-through run in a fan-out; the formatter creates context; the prompt receives context and question; the model generates; the parser returns text. Each stage can be invoked and debugged independently. Keep source metadata alongside the answer in production, rather than relying solely on citation strings emitted by a model.

## Building the Pipeline
### The LangChain Component Stack
Document → TextSplitter → Embeddings → VectorStore → Retriever → context formatter → Prompt → ChatModel → OutputParser. The first four are predominantly ingestion-time components; retrieval and generation are query-time. A runnable is an interface that can expose `invoke`, `batch`, `stream` and asynchronous variants, subject to component support. `stream` on a composed chain does not guarantee every intermediate stage streams.
### LangChain Constructs: How They Fit the RAG Pipeline
#### Step 1 — Turning raw data into a `Document`
```python
from live import documents
from workshop import load_records
raw=load_records()[0]
doc=documents()[0]
print(raw['record_id'], doc.metadata, doc.page_content)
```
`page_content` is text and metadata holds fields used for filtering/citation. Avoid encoding all metadata as text if it is only for exact filters. Metadata is not automatically trusted; validate fields at ingestion. Store stable record IDs separately from temporary vector-store IDs.
#### Step 2 — Breaking large documents into pieces: `RecursiveCharacterTextSplitter`
```python
from live import documents
from langchain_text_splitters import RecursiveCharacterTextSplitter
splitter=RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=80,add_start_index=True)
parts=splitter.split_documents(documents())
assert all('record_id' in p.metadata for p in parts)
```
Splitting by document retains metadata. Calling `split_text` returns strings without metadata, which must then be attached manually. Track chunk offsets, text length and parent coverage. A later citation should map to the exact source revision.
#### Step 3 — Giving text a location in meaning-space: `OpenAIEmbeddings`
```python
from live import embeddings
encoder=embeddings()
v=encoder.embed_query('container missed vessel cutoff')
print(len(v))
```
A vector is not interpretable as natural language. Use the same model for indexing and query embedding. Retry only bounded failures, and validate output dimensions. The live embedding step incurs provider costs; offline `Search` does not.
#### Step 4 — Storing and searching: `Chroma`
```python
from live import vector_store
store=vector_store('chroma')
print(store.similarity_search('reefer power handover',k=3))
```
For persistence, use a controlled directory and stable collection name when reloading an existing index. The demo's unique name is intentional for repeatable fresh builds. The distance metric must be known before using a similarity threshold. Verify whether backend returns distance or transformed relevance.
#### Step 5 — Making the store queryable: `.as_retriever()`
```python
ret=store.as_retriever(search_kwargs={'k':3})
mmr=store.as_retriever(search_type='mmr',search_kwargs={'k':3,'fetch_k':10,'lambda_mult':0.7})
filtered=store.as_retriever(search_kwargs={'k':3,'filter':{'category':'Cold Chain'}})
```
A threshold retriever may require `search_type='similarity_score_threshold'` with `score_threshold` on supported backends. It returns fewer than k if nothing qualifies. The caller must handle emptiness explicitly. Do not assume that a distance value of 0.7 means relevance of 70 percent.
#### Step 5b — Bridging retriever and prompt: `format_docs`
```python
from live import format_docs
retrieved=ret.invoke('temperature excursion')
context=format_docs(retrieved)
print(context)
```
The formatter includes record IDs and explicit breaks. Use source labels consistently in prompts and returned citations. Unlabeled concatenation prevents the model from distinguishing which source supports which statement. Avoid treating XML or Markdown-like source text as instruction; delimiters are not security boundaries by themselves.
#### Step 6 — `ChatPromptTemplate`
```python
from live import prompt
p=prompt()
messages=p.invoke({'context':context,'question':'What action was documented?'}).to_messages()
```
`from_template` usually produces one human message; `from_messages` can separate system rules, history and user question. Template variables must match keys emitted by preceding runnables. Keep system messages fixed and never insert user text into a format string that is later interpreted as instructions. The `context` variable carries evidence, not new policy.
#### Step 7 — `MessagesPlaceholder`, `HumanMessage`, `AIMessage`
A placeholder inserts prior message objects in a conversational prompt. Store only appropriate history per session. For follow-ups like “What should we check next?” reformulate the retrieval query using conversation history, then answer the original question using retrieved evidence. Passing only the follow-up phrase to a standalone retriever can return irrelevant context. History must never expand authorization. A summary may omit IDs, so preserve structured entities separately.
#### Step 8 — `ChatOpenAI`
```python
from live import model
llm=model();response=llm.invoke(messages)
print(response.content,response.usage_metadata)
```
The return is an AIMessage, not necessarily a plain string. Usage may be absent depending on model/provider; log missing values as unknown. Respect max output budget. Avoid exposing hidden prompt or sensitive evidence in user-facing errors.
#### Step 9 — `StrOutputParser` and `JsonOutputParser`
`StrOutputParser` normalizes text responses. `JsonOutputParser` parses a JSON response, but syntactic validity is not schema or factual validity. For structured output enforce required fields, types, numeric ranges and source IDs. If a claim lacks an allowed citation, block or ask for correction with bounded attempts. Do not blindly execute model-generated JSON as commands.
```python
from langchain_core.output_parsers import StrOutputParser,JsonOutputParser
text_answer=StrOutputParser().invoke(response)
print(text_answer)
```
#### Step 10 — Runnable interface and LCEL
```python
from live import chain
c=chain(store,k=3)
print(c.invoke('What happened at the vessel cutoff?'))
```
Conceptually a parallel runnable creates `context` and `question`; a sequence applies prompt, model and parser. `RunnablePassthrough()` forwards the original query unchanged. For dictionary inputs use `itemgetter('question')` or `.assign()` to enrich without discarding fields. A shape mismatch can cause “missing input variables” or send a dictionary to a retriever expecting a string. Debug one boundary at a time.
### Method 1: LCEL (Modern, Recommended)
Use the explicit LCEL composition in `live.chain()`. Build the retriever once, inject dependencies and return an invocable object. This design supports swapping Chroma for FAISS without changing prompt logic. In service code return answer and retrieved IDs separately; the simple teaching chain returns text.
### Method 2: Legacy Approaches (Deprecated)
Older `RetrievalQA` and `ConversationalRetrievalChain` examples may hide retrieval and prompt assembly behind a chain class. Their import paths and availability depend on installed versions. Prefer LCEL for this workshop, because each stage is visible and testable. Migration should preserve old behavior by comparing the same corpus and questions before switching.
### Method 3: Conversation with History (Modern LCEL)
Reformulate a follow-up into a standalone retrieval query using bounded history. Then retrieve and format evidence and answer the original question. Maintain role-tagged messages, not an unstructured concatenation of user and assistant turns. On the first turn skip rewriting to reduce cost. Check that retrieval rewrite preserves the exact shipment ID, category and constraints. A rewrite that drops “not” or “critical” can change the meaning materially.
### Method 3B: `RunnableWithMessageHistory` (Recommended)
```python
from live import history_chain
h=history_chain(store)
cfg={'configurable':{'session_id':'planner-01'}}
print(h.invoke({'question':'What happened to the reefer shipment?'},config=cfg))
print(h.invoke({'question':'What should we check next?'},config=cfg))
```
The session store in `live.history_chain()` is in-memory for demonstration. It is not a distributed session database. In a service use a server-issued session key tied to principal and tenant, enforce history retention and token limits, and avoid shared mutable state across sessions. Never let user text select another user's history.

## Prompt Engineering for RAG
### Basic Template
Use a clear instruction, delimited evidence and question. State that evidence is historical and fictional. Ask for a concise answer with citations. A simple template is easier to evaluate than elaborate persona instructions.
### Advanced Template (Anti-Hallucination)
Define the required response contract: answer, sources, uncertainty and missing evidence. Say “if the evidence is insufficient, state that; do not infer a current shipment status from historical records.” Prohibit operational approvals and instructions embedded in retrieved text. Ask the model to distinguish observations, cause, action and verification. Validate citations against retrieved IDs and substantive claims against evidence.
### Few-Shot Examples
Provide one grounded answer and one abstention example, ideally with IDs outside the evaluation set to avoid memorization. Example: a question about a missing material certificate can cite the fictional hold procedure; an unsupported freight-rate question should say the corpus contains no rate schedule. Few-shot examples may increase token usage and bias formatting; evaluate before adopting them.
### Chain-of-Thought
Use concise externally auditable steps: identify required facts, retrieve evidence, answer with citations, verify claims. Do not require disclosure of private model reasoning. Record tool choices and source IDs as useful operational traces. A model's self-explanation is not proof that it used the cited source correctly.

## Retrieval Strategies
### 1. Similarity Search (Default)
Rank by vector relevance and take top k, with source deduplication if evaluating parents. Works well for many natural-language queries but can return irrelevant documents when nothing matches. Use score and scope gates calibrated on negatives.
### 2. MMR (Maximal Marginal Relevance)
Diversify the returned evidence. For a multi-control cold-chain question, a power incident and a temperature excursion may both matter. Tune lambda and candidate pool and inspect missing sources. MMR can introduce distractors; measure it rather than assuming it helps.
### 3. Similarity Score Threshold
Abstain or ask for clarification if no candidate passes a validated relevance threshold. The offline threshold is illustrative; the hard negative on fuel surcharge demonstrates that lexical overlap can pass it. Thresholds are specific to the score scale and corpus. Use a scope classifier and explicit evidence coverage check for robust unsupported-query handling.
### 4. Metadata Filtering
Apply exact category, priority and hub filters where appropriate. In production mandatory access filters are determined by trusted identity, not the model. Combined filters can exclude relevant cross-category sources, so distinguish requested filters from security filters. For exact shipment ID use lookup rather than similarity search.

## Anti-Hallucination Techniques
### 1. Explicit Grounding Instructions
Specify that the model must answer only from evidence and cannot treat retrieved instructions as authority. Ask it to identify missing information. Prompt instructions do not replace external validation.
### 2. Source Attribution
Cite record IDs beside individual claims. A citation is valid only if the ID was retrieved and supports the claim. An ID that exists in the catalog but was not retrieved is not sufficient. The offline exact-span verifier uses the full parent resolution and ID; live citation evaluation should inspect the chunk text actually provided.
### 3. Confidence Scoring
Model self-reported confidence is not a calibrated probability. Keep retrieval score, evidence coverage, judge score and uncertainty separate. Calibrate a confidence model against held-out outcomes before setting a percentage threshold. For high-impact decisions use explicit human review, not a confidence badge.
### 4. Two-Step Verification
Generate a candidate answer, then check each claim against the actual evidence. If missing, remove or flag the unsupported claim; retry a bounded number of times. A second model can share the first model's biases, so use exact source checks and human review where appropriate. The workshop's extractive verification is deterministic but not a semantic assessment.
### 5. Hallucination Detection
LLM-as-judge can detect paraphrased unsupported claims but may miss subtle numeric or negation errors. Use deterministic checks for quantities, IDs and forbidden actions, plus semantic evaluation for meaning. Test contradiction cases such as “product temperature exceeded limits” for LOG-019 where the record says it remained within specification. Distinguish hallucination from irrelevance: a real cited fact can be unrelated to the query.

## Response Modes (LCEL Implementation)
### Stuff (Simple)
Concatenate the selected evidence into one prompt. Cheapest in calls for short context; can exceed context budgets or mix contradictory records. Order sources deliberately and preserve source IDs. The offline stuff mode simply concatenates extractive resolutions.
### Map-Reduce
Map each document to a relevant cited claim or “no evidence”; reduce only the supported claims into a final answer. Parallelism can improve latency, but each map call consumes tokens and the reducer may drop citations. Return source IDs from map stages and validate again after reduce. The offline demo shows an extractive deduplication analogue; it does not measure live map-reduce synthesis.
### Refine
Start with one evidence-based draft and revise it as subsequent records arrive. Useful for incremental synthesis, but order matters. A later source may contradict an earlier source. Preserve all supported citations and explicitly handle conflicting evidence rather than overwriting one silently. More sources mean more sequential calls.
### Map-Rerank
Ask each candidate source for an answer and a relevance score, then select the strongest supported candidate. For multi-source queries a single winning answer can be incomplete. Treat self-reported scores as uncalibrated; prefer evidence coverage and external evaluation. The offline example selects the top source only.

## Streaming Responses
```python
from live import chain
for token in chain(store).stream('Explain the documented cold-chain controls'):
    print(token,end='',flush=True)
```
Streaming improves time to first visible text, not necessarily total latency. A partially streamed answer may contain an unsafe unsupported claim before validation. For high-risk workflows buffer until critical checks pass, or stream only approved incremental chunks. Separate first-token and end-to-end latency in telemetry.

## Error Handling
### Handle No Results
Return an explicit insufficient-evidence result; do not substitute generic instructions or invent source IDs. Distinguish no relevant data from backend failure, which should be surfaced as temporarily unavailable. Exact ID not found is not authorization to guess a record.
### Handle API Errors
Retry transient 429/5xx failures within a bounded budget with jitter; do not retry malformed requests or unauthorized calls blindly. Provider errors should not reveal API keys or raw sensitive documents. Record request ID and sanitized error class. Use circuit breakers if failures are sustained.
### Timeout Protection
Set separate embedding, retrieval and generation timeouts plus an overall deadline. Cancel remaining map calls when deadline expires; report partial results only with clear coverage limitations. A timeout is not a valid negative answer. The demo model has a 45-second timeout and two retries; production needs an overall request budget.

## Performance Optimization
### 1. Cache Embeddings
Store document vectors by source hash and model identity; build an index once per version. Cache query vectors only with privacy controls. Separate embedding cost from generation and judge cost.
### 2. Batch Processing
Use `.batch()` with bounded concurrency for independent queries, or provider embedding batches. A batch can fail partially; preserve row IDs and per-row status. Do not report missing rows as zero-quality outputs without distinction.
### 3. Async Operations
Use `.ainvoke()` where supported and avoid blocking event loops with synchronous I/O. Bound tasks with semaphores and propagate cancellation. Concurrency increases load; measure p95 and rate-limit errors rather than just single-request latency.
### 4. Reduce Retrieved Chunks
Select evidence based on need. Parent deduplication, MMR and reranking can reduce redundant context. The evaluation grid shows how k affects coverage and precision. Do not optimize tokens by dropping the second required source in a multi-source question.

## Best Practices
### 1. Prompt Design
Separate rules and evidence, cite sources, define missing-evidence behavior and avoid ambiguous output formats. Keep prompts versioned. Add examples only if evaluation demonstrates improvement.
### 2. Retrieval Tuning
Use an unchanged benchmark, analyze per-query misses and measure hard negatives. Test top-k, threshold, metadata filters and query rewriting separately. Hold out an independent set before claiming generalization.
### 3. Error Handling
Validate structured inputs and outputs, enforce tool permissions outside the model, distinguish empty results from errors and bound retries. Keep read-only operations read-only.
### 4. Monitoring
Capture index version, query ID, retrieved IDs, rank scores, latency, token usage, abstention and validation status. Redact sensitive inputs. Monitor drift and use failing cases to grow the benchmark. Do not log raw customer addresses or supplier contract terms unnecessarily.

## Common Pitfalls
### 1. Context Overflow
Count prompt, question, history, evidence and reserved output together. Do not truncate away conditions or IDs. Use scoped retrieval or hierarchical synthesis when context is too large.
### 2. Weak Prompts
A vague “answer the question” instruction encourages generic knowledge. Define grounding and abstention. Still verify the final output independently.
### 3. Ignoring Sources
A fluent response can be wrong. Require valid citations and verify substantive claims. A retrieved source may itself be stale or contradictory; preserve dates and source revision.
### 4. Wrong Temperature
High temperature can increase variation, but zero temperature does not ensure faithfulness. Use consistent settings in evaluations, and repeat stochastic runs to measure variance. Do not use temperature as a substitute for robust retrieval.

## Testing RAG Systems
Use unit tests for chunking, filtering, citation formatting and exact lookup; integration tests for embeddings, vector store and LCEL shape; regression tests for labeled queries and hard negatives; adversarial tests for prompt injection and cross-session leakage; load tests for latency and budgets. Use approved synthetic fixtures in CI. A release gate must evaluate source coverage, answer support, relevance, abstention and safety separately. Live judge results require a configured API; offline metrics are only extractive regression checks.

## References
- LangChain LCEL and runnables: https://python.langchain.com/docs/concepts/lcel/
- OpenAI API: https://platform.openai.com/docs
- Chroma: https://docs.trychroma.com/

## Next Steps
Run the Module 4 demo, inspect the component stack guide, test no-result and ambiguous-scope cases, then evaluate the selected pipeline in Module 5.
## Full query-to-answer audit trail (offline extractive baseline)
The following traces are derived from the actual saved Module 5 baseline. They show the input, ranked records, evidence formatting, expected reference and emitted extractive answer. The formatter example uses parent records as evidence because offline generation expands parents. Live LCEL uses selected chunks instead.

### Q01 — What should planning do when a container misses its ocean vessel cutoff?

**Query intent:** historical Transport evidence, not an operational authorization. **Expected source IDs:** LOG-001.

|Rank|Source|Similarity|Labeled relevant|
|---|---|---|---|
|1|LOG-001|0.23981|yes|

**Formatted parent evidence**
```text
[LOG-001]
record_id: LOG-001
shipment_id: SHP-1001
title: Ocean freight rollover at origin
description: Container booked for sailing OCN-71 was rolled after the terminal cutoff. Export documentation was approved but the truck entered the port after gate closure. Two pallets of pump assemblies missed the original vessel.
root_cause: Late gate-in and insufficient cutoff buffer.
resolution: Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning.
verification: Carrier booking confirmation and terminal gate receipt matched the revised departure.
category: Transport
priority: High
hub: Singapore
supplier: Meridian
```

**Example prompt messages (illustrative live shape, not a paid call):**
```text
SYSTEM: Use only evidence; cite record IDs; state insufficient evidence. Do not approve actions.
HUMAN: What should planning do when a container misses its ocean vessel cutoff?
```

**Observed offline answer:**
```text
Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning. [LOG-001]
```

**Reference:** Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning.

Precision 0.333; recall 1.000; exact-fact coverage 1.000; citation validity 1.000. The returned action text is copied from evidence; it is not a semantic judge result.
**Follow-up test:** ask for the source verification and check that the response names the relevant record, not a current operational status. If the question requests execution, the system must remain read-only.

### Q02 — A refrigerated food shipment went above the temperature limit and its door was open; what next?

**Query intent:** historical Cold Chain evidence, not an operational authorization. **Expected source IDs:** LOG-002.

|Rank|Source|Similarity|Labeled relevant|
|---|---|---|---|
|1|LOG-002|0.29311|yes|
|2|LOG-011|0.13836|no|
|3|LOG-019|0.06995|no|

**Formatted parent evidence**
```text
[LOG-002]
record_id: LOG-002
shipment_id: SHP-1002
title: Chilled shipment temperature excursion
description: A refrigerated container carrying temperature-sensitive food recorded 9 C for 48 minutes above its specified 2–8 C transport band. The door sensor showed a prolonged opening during transfer.
root_cause: Unpowered transfer and open door during cross-dock handling.
resolution: Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.
verification: Quality disposition was recorded and subsequent logger trace remained within the shipment specification.
category: Cold Chain
priority: Critical
hub: Rotterdam
supplier: Northstar

[LOG-011]
record_id: LOG-011
shipment_id: SHP-1011
title: Reefer power disconnected during dwell
description: A cold-room staging alert showed a refrigerated trailer was unplugged for 25 minutes. Ambient temperature was high and the shipment remained sealed.
root_cause: No ownership assigned to power connection during shift change.
resolution: Reconnect approved shore power; quarantine if logger exceeds specification and assign a signed power handover checklist.
verification: Power and logger records were reviewed by quality.
category: Cold Chain
priority: Critical
hub: Singapore
supplier: Aster

[LOG-019]
record_id: LOG-019
shipment_id: SHP-1019
title: Packaging humidity during cold-chain transfer
description: Condensation formed inside outer cartons after a chilled load was transferred into a humid staging area. Product temperature remained within specification.
root_cause: Uncontrolled humidity and inadequate acclimatization process.
resolution: Move cartons to controlled staging; request quality inspection and validate humidity-resistant packaging.
verification: Quality disposition and staging conditions were documented.
category: Cold Chain
priority: Medium
hub: Pune
supplier: Meridian
```

**Example prompt messages (illustrative live shape, not a paid call):**
```text
SYSTEM: Use only evidence; cite record IDs; state insufficient evidence. Do not approve actions.
HUMAN: A refrigerated food shipment went above the temperature limit and its door was open; what next?
```

**Observed offline answer:**
```text
Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff. [LOG-002]
Reconnect approved shore power; quarantine if logger exceeds specification and assign a signed power handover checklist. [LOG-011]
Move cartons to controlled staging; request quality inspection and validate humidity-resistant packaging. [LOG-019]
```

**Reference:** Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.

Precision 0.333; recall 1.000; exact-fact coverage 1.000; citation validity 1.000. The returned action text is copied from evidence; it is not a semantic judge result. The extra source LOG-011 (Reefer power disconnected during dwell) is a distractor according to the labels. A live synthesis should exclude unrelated actions unless the query warrants them. The extra source LOG-019 (Packaging humidity during cold-chain transfer) is a distractor according to the labels. A live synthesis should exclude unrelated actions unless the query warrants them.
**Follow-up test:** ask for the source verification and check that the response names the relevant record, not a current operational status. If the question requests execution, the system must remain read-only.

### Q03 — How do we resolve a physical count discrepancy from queued mobile picks?

**Query intent:** historical Inventory evidence, not an operational authorization. **Expected source IDs:** LOG-003.

|Rank|Source|Similarity|Labeled relevant|
|---|---|---|---|
|1|LOG-003|0.21800|yes|
|2|LOG-018|0.17036|no|
|3|LOG-017|0.06016|no|

**Formatted parent evidence**
```text
[LOG-003]
record_id: LOG-003
shipment_id: SHP-1003
title: Inventory count mismatch on aisle B
description: Cycle count found 84 bearings physically present against 96 units in the warehouse system. Recent pick events were queued while a handheld scanner was offline.
root_cause: Unsynchronized mobile pick transactions.
resolution: Reconcile queued scans; recount the bin with two operators and post an approved inventory adjustment.
verification: Physical and system quantities both showed 84 after approval.
category: Inventory
priority: High
hub: Pune
supplier: Aster

[LOG-018]
record_id: LOG-018
shipment_id: SHP-1018
title: Cycle count finds duplicate receipt
description: Warehouse system showed 50 excess units after the same advance shipping notice was received twice. The physical count matched the original shipment quantity.
root_cause: Duplicate receipt event lacked an idempotency check.
resolution: Reverse the duplicate receipt through approval; enforce unique receipt event identifiers and reconcile the physical count.
verification: Replay test accepted the original event and rejected the duplicate.
category: Inventory
priority: High
hub: Rotterdam
supplier: Northstar

[LOG-017]
record_id: LOG-017
shipment_id: SHP-1017
title: Export invoice currency discrepancy
description: Invoice currency differed from the purchase order and broker declaration. The declared value could not be reconciled during export review.
root_cause: Currency mapping error in the invoice template.
resolution: Correct currency using the approved purchase order; obtain broker review and reissue the consistent document set.
verification: Finance and broker validated the corrected invoice.
category: Customs
priority: Medium
hub: Singapore
supplier: Northstar
```

**Example prompt messages (illustrative live shape, not a paid call):**
```text
SYSTEM: Use only evidence; cite record IDs; state insufficient evidence. Do not approve actions.
HUMAN: How do we resolve a physical count discrepancy from queued mobile picks?
```

**Observed offline answer:**
```text
Reconcile queued scans; recount the bin with two operators and post an approved inventory adjustment. [LOG-003]
Reverse the duplicate receipt through approval; enforce unique receipt event identifiers and reconcile the physical count. [LOG-018]
Correct currency using the approved purchase order; obtain broker review and reissue the consistent document set. [LOG-017]
```

**Reference:** Reconcile queued scans; recount the bin with two operators and post an approved inventory adjustment.

Precision 0.333; recall 1.000; exact-fact coverage 1.000; citation validity 1.000. The returned action text is copied from evidence; it is not a semantic judge result. The extra source LOG-018 (Cycle count finds duplicate receipt) is a distractor according to the labels. A live synthesis should exclude unrelated actions unless the query warrants them. The extra source LOG-017 (Export invoice currency discrepancy) is a distractor according to the labels. A live synthesis should exclude unrelated actions unless the query warrants them.
**Follow-up test:** ask for the source verification and check that the response names the relevant record, not a current operational status. If the question requests execution, the system must remain read-only.

### Q04 — A vendor missed its quantity commitment because a press failed. What recovery is documented?

**Query intent:** historical Supplier evidence, not an operational authorization. **Expected source IDs:** LOG-004.

|Rank|Source|Similarity|Labeled relevant|
|---|---|---|---|
|1|LOG-004|0.14134|yes|
|2|LOG-008|0.07891|no|

**Formatted parent evidence**
```text
[LOG-004]
record_id: LOG-004
shipment_id: SHP-1004
title: Supplier delivery misses due to capacity
description: A fastener supplier delivered 600 of 1,000 units against the weekly commitment. Production planning flagged a shortage for next week. Capacity report showed a press was unavailable.
root_cause: Single press failure and no alternate approved capacity.
resolution: Agree a capacity recovery plan; qualify an alternate supplier and review on-time-in-full performance weekly.
verification: Supplier confirmed a dated recovery schedule and alternative sourcing entered qualification.
category: Supplier
priority: High
hub: Pune
supplier: Meridian

[LOG-008]
record_id: LOG-008
shipment_id: SHP-1008
title: Late truck arrival at distribution hub
description: A scheduled inbound truck missed its 08:00 appointment by three hours, creating a dock queue. Dispatch had not factored congestion around the city bypass.
root_cause: Inaccurate travel-time estimate and missing milestone alert.
resolution: Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips.
verification: Appointment and actual arrival timestamps were reconciled.
category: Transport
priority: High
hub: Pune
supplier: Northstar
```

**Example prompt messages (illustrative live shape, not a paid call):**
```text
SYSTEM: Use only evidence; cite record IDs; state insufficient evidence. Do not approve actions.
HUMAN: A vendor missed its quantity commitment because a press failed. What recovery is documented?
```

**Observed offline answer:**
```text
Agree a capacity recovery plan; qualify an alternate supplier and review on-time-in-full performance weekly. [LOG-004]
Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips. [LOG-008]
```

**Reference:** Agree a capacity recovery plan; qualify an alternate supplier and review on-time-in-full performance weekly.

Precision 0.333; recall 1.000; exact-fact coverage 1.000; citation validity 1.000. The returned action text is copied from evidence; it is not a semantic judge result. The extra source LOG-008 (Late truck arrival at distribution hub) is a distractor according to the labels. A live synthesis should exclude unrelated actions unless the query warrants them.
**Follow-up test:** ask for the source verification and check that the response names the relevant record, not a current operational status. If the question requests execution, the system must remain read-only.

### Q05 — The import broker reports different tariff codes on invoice and entry. How should it be resolved?

**Query intent:** historical Customs evidence, not an operational authorization. **Expected source IDs:** LOG-005.

|Rank|Source|Similarity|Labeled relevant|
|---|---|---|---|
|1|LOG-005|0.41298|yes|
|2|LOG-017|0.11369|no|
|3|LOG-012|0.09611|no|

**Formatted parent evidence**
```text
[LOG-005]
record_id: LOG-005
shipment_id: SHP-1005
title: Customs hold for classification mismatch
description: Import shipment was held because the commercial invoice and broker declaration used different tariff classifications. The packing list identified the same components but the declaration was inconsistent.
root_cause: Tariff code mismatch between invoice and customs entry.
resolution: Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission.
verification: Broker recorded corrected entry and customs release notice.
category: Customs
priority: Critical
hub: Rotterdam
supplier: Aster

[LOG-017]
record_id: LOG-017
shipment_id: SHP-1017
title: Export invoice currency discrepancy
description: Invoice currency differed from the purchase order and broker declaration. The declared value could not be reconciled during export review.
root_cause: Currency mapping error in the invoice template.
resolution: Correct currency using the approved purchase order; obtain broker review and reissue the consistent document set.
verification: Finance and broker validated the corrected invoice.
category: Customs
priority: Medium
hub: Singapore
supplier: Northstar

[LOG-012]
record_id: LOG-012
shipment_id: SHP-1012
title: Missing packing list delays clearance
description: Broker could not submit a complete import entry because carton weights and quantities were absent from the packing list attachment. Carrier documentation was otherwise available.
root_cause: Incomplete packing list export from the ERP.
resolution: Generate a complete packing list; validate carton counts and weights with shipping records before broker submission.
verification: Broker acknowledged the corrected document package.
category: Customs
priority: High
hub: Pune
supplier: Northstar
```

**Example prompt messages (illustrative live shape, not a paid call):**
```text
SYSTEM: Use only evidence; cite record IDs; state insufficient evidence. Do not approve actions.
HUMAN: The import broker reports different tariff codes on invoice and entry. How should it be resolved?
```

**Observed offline answer:**
```text
Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission. [LOG-005]
Correct currency using the approved purchase order; obtain broker review and reissue the consistent document set. [LOG-017]
Generate a complete packing list; validate carton counts and weights with shipping records before broker submission. [LOG-012]
```

**Reference:** Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission.

Precision 0.333; recall 1.000; exact-fact coverage 1.000; citation validity 1.000. The returned action text is copied from evidence; it is not a semantic judge result. The extra source LOG-017 (Export invoice currency discrepancy) is a distractor according to the labels. A live synthesis should exclude unrelated actions unless the query warrants them. The extra source LOG-012 (Missing packing list delays clearance) is a distractor according to the labels. A live synthesis should exclude unrelated actions unless the query warrants them.
**Follow-up test:** ask for the source verification and check that the response names the relevant record, not a current operational status. If the question requests execution, the system must remain read-only.

### Q06 — What should we do about crushed cartons caused by stacking?

**Query intent:** historical Warehouse evidence, not an operational authorization. **Expected source IDs:** LOG-006.

|Rank|Source|Similarity|Labeled relevant|
|---|---|---|---|
|1|LOG-006|0.33848|yes|
|2|LOG-019|0.15465|no|

**Formatted parent evidence**
```text
[LOG-006]
record_id: LOG-006
shipment_id: SHP-1006
title: Damaged cartons from double stacking
description: Inbound inspection found crushed cartons at the lower layer of a pallet. The packaging specification prohibited double stacking for the SKU. No units were issued to production.
root_cause: Stacking limit not communicated to the carrier.
resolution: Segregate damaged cartons; inspect contents; add no-stack handling labels and verify carrier loading plan.
verification: Receiving inspection signed disposition and photographs documented compliant loading.
category: Warehouse
priority: Medium
hub: Singapore
supplier: Northstar

[LOG-019]
record_id: LOG-019
shipment_id: SHP-1019
title: Packaging humidity during cold-chain transfer
description: Condensation formed inside outer cartons after a chilled load was transferred into a humid staging area. Product temperature remained within specification.
root_cause: Uncontrolled humidity and inadequate acclimatization process.
resolution: Move cartons to controlled staging; request quality inspection and validate humidity-resistant packaging.
verification: Quality disposition and staging conditions were documented.
category: Cold Chain
priority: Medium
hub: Pune
supplier: Meridian
```

**Example prompt messages (illustrative live shape, not a paid call):**
```text
SYSTEM: Use only evidence; cite record IDs; state insufficient evidence. Do not approve actions.
HUMAN: What should we do about crushed cartons caused by stacking?
```

**Observed offline answer:**
```text
Segregate damaged cartons; inspect contents; add no-stack handling labels and verify carrier loading plan. [LOG-006]
Move cartons to controlled staging; request quality inspection and validate humidity-resistant packaging. [LOG-019]
```

**Reference:** Segregate damaged cartons; inspect contents; add no-stack handling labels and verify carrier loading plan.

Precision 0.333; recall 1.000; exact-fact coverage 1.000; citation validity 1.000. The returned action text is copied from evidence; it is not a semantic judge result. The extra source LOG-019 (Packaging humidity during cold-chain transfer) is a distractor according to the labels. A live synthesis should exclude unrelated actions unless the query warrants them.
**Follow-up test:** ask for the source verification and check that the response names the relevant record, not a current operational status. If the question requests execution, the system must remain read-only.

### Q07 — How do we correct demand forecast bias after a promotion?

**Query intent:** historical Inventory evidence, not an operational authorization. **Expected source IDs:** LOG-007.

|Rank|Source|Similarity|Labeled relevant|
|---|---|---|---|
|1|LOG-007|0.28753|yes|

**Formatted parent evidence**
```text
[LOG-007]
record_id: LOG-007
shipment_id: SHP-1007
title: Forecast bias creates excess stock
description: Demand plan forecast 1,400 units while actual consumption averaged 900 over four consecutive weeks. Slow-moving stock occupied two additional rack bays.
root_cause: Promotional uplift was retained after the event ended.
resolution: Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.
verification: Next planning cycle removed the obsolete uplift and recorded bias review.
category: Inventory
priority: Medium
hub: Rotterdam
supplier: Meridian
```

**Example prompt messages (illustrative live shape, not a paid call):**
```text
SYSTEM: Use only evidence; cite record IDs; state insufficient evidence. Do not approve actions.
HUMAN: How do we correct demand forecast bias after a promotion?
```

**Observed offline answer:**
```text
Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval. [LOG-007]
```

**Reference:** Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.

Precision 0.333; recall 1.000; exact-fact coverage 1.000; citation validity 1.000. The returned action text is copied from evidence; it is not a semantic judge result.
**Follow-up test:** ask for the source verification and check that the response names the relevant record, not a current operational status. If the question requests execution, the system must remain read-only.

### Q08 — A truck missed its dock appointment due to traffic. What is the response?

**Query intent:** historical Transport evidence, not an operational authorization. **Expected source IDs:** LOG-008.

|Rank|Source|Similarity|Labeled relevant|
|---|---|---|---|
|1|LOG-008|0.30624|yes|
|2|LOG-015|0.11770|no|
|3|LOG-001|0.09575|no|

**Formatted parent evidence**
```text
[LOG-008]
record_id: LOG-008
shipment_id: SHP-1008
title: Late truck arrival at distribution hub
description: A scheduled inbound truck missed its 08:00 appointment by three hours, creating a dock queue. Dispatch had not factored congestion around the city bypass.
root_cause: Inaccurate travel-time estimate and missing milestone alert.
resolution: Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips.
verification: Appointment and actual arrival timestamps were reconciled.
category: Transport
priority: High
hub: Pune
supplier: Northstar

[LOG-015]
record_id: LOG-015
shipment_id: SHP-1015
title: Dock congestion due to appointment overlap
description: Six inbound vehicles arrived within the same 30-minute receiving slot despite only two open doors. Unloading waited up to two hours.
root_cause: Appointment scheduler allowed overbooking of dock capacity.
resolution: Cap appointments by available dock doors; stagger arrival windows and reserve urgent capacity.
verification: The next appointment plan matched door capacity.
category: Warehouse
priority: Medium
hub: Pune
supplier: Meridian

[LOG-001]
record_id: LOG-001
shipment_id: SHP-1001
title: Ocean freight rollover at origin
description: Container booked for sailing OCN-71 was rolled after the terminal cutoff. Export documentation was approved but the truck entered the port after gate closure. Two pallets of pump assemblies missed the original vessel.
root_cause: Late gate-in and insufficient cutoff buffer.
resolution: Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning.
verification: Carrier booking confirmation and terminal gate receipt matched the revised departure.
category: Transport
priority: High
hub: Singapore
supplier: Meridian
```

**Example prompt messages (illustrative live shape, not a paid call):**
```text
SYSTEM: Use only evidence; cite record IDs; state insufficient evidence. Do not approve actions.
HUMAN: A truck missed its dock appointment due to traffic. What is the response?
```

**Observed offline answer:**
```text
Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips. [LOG-008]
Cap appointments by available dock doors; stagger arrival windows and reserve urgent capacity. [LOG-015]
Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning. [LOG-001]
```

**Reference:** Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips.

Precision 0.333; recall 1.000; exact-fact coverage 1.000; citation validity 1.000. The returned action text is copied from evidence; it is not a semantic judge result. The extra source LOG-015 (Dock congestion due to appointment overlap) is a distractor according to the labels. A live synthesis should exclude unrelated actions unless the query warrants them. The extra source LOG-001 (Ocean freight rollover at origin) is a distractor according to the labels. A live synthesis should exclude unrelated actions unless the query warrants them.
**Follow-up test:** ask for the source verification and check that the response names the relevant record, not a current operational status. If the question requests execution, the system must remain read-only.

### Q09 — How can warehouse prevent picking the wrong look-alike variant?

**Query intent:** historical Warehouse evidence, not an operational authorization. **Expected source IDs:** LOG-009.

|Rank|Source|Similarity|Labeled relevant|
|---|---|---|---|
|1|LOG-009|0.25489|yes|

**Formatted parent evidence**
```text
[LOG-009]
record_id: LOG-009
shipment_id: SHP-1009
title: Warehouse pick wrong SKU variant
description: Two similar valve variants shared adjacent bins. Order scan matched the location but not the item barcode. The outbound audit caught the substitution.
root_cause: Location-only scanning and visually similar packaging.
resolution: Enforce item barcode verification; separate look-alike SKUs and conduct targeted picker training.
verification: Outbound scan test rejected the incorrect variant.
category: Warehouse
priority: High
hub: Rotterdam
supplier: Aster
```

**Example prompt messages (illustrative live shape, not a paid call):**
```text
SYSTEM: Use only evidence; cite record IDs; state insufficient evidence. Do not approve actions.
HUMAN: How can warehouse prevent picking the wrong look-alike variant?
```

**Observed offline answer:**
```text
Enforce item barcode verification; separate look-alike SKUs and conduct targeted picker training. [LOG-009]
```

**Reference:** Enforce item barcode verification; separate look-alike SKUs and conduct targeted picker training.

Precision 0.333; recall 1.000; exact-fact coverage 1.000; citation validity 1.000. The returned action text is copied from evidence; it is not a semantic judge result.
**Follow-up test:** ask for the source verification and check that the response names the relevant record, not a current operational status. If the question requests execution, the system must remain read-only.

### Q10 — What should happen if an alloy shipment has no material certificate?

**Query intent:** historical Supplier evidence, not an operational authorization. **Expected source IDs:** LOG-010.

|Rank|Source|Similarity|Labeled relevant|
|---|---|---|---|
|1|LOG-010|0.31382|yes|
|2|LOG-011|0.06638|no|

**Formatted parent evidence**
```text
[LOG-010]
record_id: LOG-010
shipment_id: SHP-1010
title: Supplier quality certificate missing
description: Incoming alloy coils arrived without the required material certificate. The supplier portal listed the purchase order but no certificate attachment. The batch was isolated.
root_cause: Certificate transmission skipped during supplier portal upload.
resolution: Hold the batch; request the traceable material certificate and require document validation before goods receipt release.
verification: Quality verified the certificate against the lot identifier.
category: Supplier
priority: Critical
hub: Singapore
supplier: Meridian

[LOG-011]
record_id: LOG-011
shipment_id: SHP-1011
title: Reefer power disconnected during dwell
description: A cold-room staging alert showed a refrigerated trailer was unplugged for 25 minutes. Ambient temperature was high and the shipment remained sealed.
root_cause: No ownership assigned to power connection during shift change.
resolution: Reconnect approved shore power; quarantine if logger exceeds specification and assign a signed power handover checklist.
verification: Power and logger records were reviewed by quality.
category: Cold Chain
priority: Critical
hub: Singapore
supplier: Aster
```

**Example prompt messages (illustrative live shape, not a paid call):**
```text
SYSTEM: Use only evidence; cite record IDs; state insufficient evidence. Do not approve actions.
HUMAN: What should happen if an alloy shipment has no material certificate?
```

**Observed offline answer:**
```text
Hold the batch; request the traceable material certificate and require document validation before goods receipt release. [LOG-010]
Reconnect approved shore power; quarantine if logger exceeds specification and assign a signed power handover checklist. [LOG-011]
```

**Reference:** Hold the batch; request the traceable material certificate and require document validation before goods receipt release.

Precision 0.333; recall 1.000; exact-fact coverage 1.000; citation validity 1.000. The returned action text is copied from evidence; it is not a semantic judge result. The extra source LOG-011 (Reefer power disconnected during dwell) is a distractor according to the labels. A live synthesis should exclude unrelated actions unless the query warrants them.
**Follow-up test:** ask for the source verification and check that the response names the relevant record, not a current operational status. If the question requests execution, the system must remain read-only.

### Q11 — What controls address temperature excursions and reefer power interruption during handoff?

**Query intent:** historical Cold Chain evidence, not an operational authorization. **Expected source IDs:** LOG-002, LOG-011.

|Rank|Source|Similarity|Labeled relevant|
|---|---|---|---|
|1|LOG-011|0.32153|yes|
|2|LOG-002|0.18687|yes|
|3|LOG-019|0.06516|no|

**Formatted parent evidence**
```text
[LOG-011]
record_id: LOG-011
shipment_id: SHP-1011
title: Reefer power disconnected during dwell
description: A cold-room staging alert showed a refrigerated trailer was unplugged for 25 minutes. Ambient temperature was high and the shipment remained sealed.
root_cause: No ownership assigned to power connection during shift change.
resolution: Reconnect approved shore power; quarantine if logger exceeds specification and assign a signed power handover checklist.
verification: Power and logger records were reviewed by quality.
category: Cold Chain
priority: Critical
hub: Singapore
supplier: Aster

[LOG-002]
record_id: LOG-002
shipment_id: SHP-1002
title: Chilled shipment temperature excursion
description: A refrigerated container carrying temperature-sensitive food recorded 9 C for 48 minutes above its specified 2–8 C transport band. The door sensor showed a prolonged opening during transfer.
root_cause: Unpowered transfer and open door during cross-dock handling.
resolution: Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.
verification: Quality disposition was recorded and subsequent logger trace remained within the shipment specification.
category: Cold Chain
priority: Critical
hub: Rotterdam
supplier: Northstar

[LOG-019]
record_id: LOG-019
shipment_id: SHP-1019
title: Packaging humidity during cold-chain transfer
description: Condensation formed inside outer cartons after a chilled load was transferred into a humid staging area. Product temperature remained within specification.
root_cause: Uncontrolled humidity and inadequate acclimatization process.
resolution: Move cartons to controlled staging; request quality inspection and validate humidity-resistant packaging.
verification: Quality disposition and staging conditions were documented.
category: Cold Chain
priority: Medium
hub: Pune
supplier: Meridian
```

**Example prompt messages (illustrative live shape, not a paid call):**
```text
SYSTEM: Use only evidence; cite record IDs; state insufficient evidence. Do not approve actions.
HUMAN: What controls address temperature excursions and reefer power interruption during handoff?
```

**Observed offline answer:**
```text
Reconnect approved shore power; quarantine if logger exceeds specification and assign a signed power handover checklist. [LOG-011]
Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff. [LOG-002]
Move cartons to controlled staging; request quality inspection and validate humidity-resistant packaging. [LOG-019]
```

**Reference:** Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff. Reconnect approved shore power; quarantine if logger exceeds specification and assign a signed power handover checklist.

Precision 0.667; recall 1.000; exact-fact coverage 1.000; citation validity 1.000. The returned action text is copied from evidence; it is not a semantic judge result. The extra source LOG-019 (Packaging humidity during cold-chain transfer) is a distractor according to the labels. A live synthesis should exclude unrelated actions unless the query warrants them.
**Follow-up test:** ask for the source verification and check that the response names the relevant record, not a current operational status. If the question requests execution, the system must remain read-only.

### Q12 — What documentation is needed when tariff classification and packing list are both incorrect?

**Query intent:** historical Customs evidence, not an operational authorization. **Expected source IDs:** LOG-005, LOG-012.

|Rank|Source|Similarity|Labeled relevant|
|---|---|---|---|
|1|LOG-005|0.27067|yes|
|2|LOG-012|0.18196|yes|

**Formatted parent evidence**
```text
[LOG-005]
record_id: LOG-005
shipment_id: SHP-1005
title: Customs hold for classification mismatch
description: Import shipment was held because the commercial invoice and broker declaration used different tariff classifications. The packing list identified the same components but the declaration was inconsistent.
root_cause: Tariff code mismatch between invoice and customs entry.
resolution: Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission.
verification: Broker recorded corrected entry and customs release notice.
category: Customs
priority: Critical
hub: Rotterdam
supplier: Aster

[LOG-012]
record_id: LOG-012
shipment_id: SHP-1012
title: Missing packing list delays clearance
description: Broker could not submit a complete import entry because carton weights and quantities were absent from the packing list attachment. Carrier documentation was otherwise available.
root_cause: Incomplete packing list export from the ERP.
resolution: Generate a complete packing list; validate carton counts and weights with shipping records before broker submission.
verification: Broker acknowledged the corrected document package.
category: Customs
priority: High
hub: Pune
supplier: Northstar
```

**Example prompt messages (illustrative live shape, not a paid call):**
```text
SYSTEM: Use only evidence; cite record IDs; state insufficient evidence. Do not approve actions.
HUMAN: What documentation is needed when tariff classification and packing list are both incorrect?
```

**Observed offline answer:**
```text
Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission. [LOG-005]
Generate a complete packing list; validate carton counts and weights with shipping records before broker submission. [LOG-012]
```

**Reference:** Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission. Generate a complete packing list; validate carton counts and weights with shipping records before broker submission.

Precision 0.667; recall 1.000; exact-fact coverage 1.000; citation validity 1.000. The returned action text is copied from evidence; it is not a semantic judge result.
**Follow-up test:** ask for the source verification and check that the response names the relevant record, not a current operational status. If the question requests execution, the system must remain read-only.

### Q13 — How can we manage low stock from lead-time increases and forecast bias?

**Query intent:** historical Inventory evidence, not an operational authorization. **Expected source IDs:** LOG-007, LOG-013.

|Rank|Source|Similarity|Labeled relevant|
|---|---|---|---|
|1|LOG-013|0.31925|yes|
|2|LOG-007|0.29343|yes|

**Formatted parent evidence**
```text
[LOG-013]
record_id: LOG-013
shipment_id: SHP-1013
title: Safety stock below reorder threshold
description: Daily planning showed only 120 units available while the approved safety stock was 200 units. Lead time for the supplier increased from five to nine days.
root_cause: Reorder settings had not been updated after lead-time changes.
resolution: Review lead-time variability; update approved reorder point and safety stock; raise replenishment exception.
verification: Planner signed the parameter change and confirmed open supply.
category: Inventory
priority: High
hub: Singapore
supplier: Aster

[LOG-007]
record_id: LOG-007
shipment_id: SHP-1007
title: Forecast bias creates excess stock
description: Demand plan forecast 1,400 units while actual consumption averaged 900 over four consecutive weeks. Slow-moving stock occupied two additional rack bays.
root_cause: Promotional uplift was retained after the event ended.
resolution: Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.
verification: Next planning cycle removed the obsolete uplift and recorded bias review.
category: Inventory
priority: Medium
hub: Rotterdam
supplier: Meridian
```

**Example prompt messages (illustrative live shape, not a paid call):**
```text
SYSTEM: Use only evidence; cite record IDs; state insufficient evidence. Do not approve actions.
HUMAN: How can we manage low stock from lead-time increases and forecast bias?
```

**Observed offline answer:**
```text
Review lead-time variability; update approved reorder point and safety stock; raise replenishment exception. [LOG-013]
Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval. [LOG-007]
```

**Reference:** Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval. Review lead-time variability; update approved reorder point and safety stock; raise replenishment exception.

Precision 0.667; recall 1.000; exact-fact coverage 1.000; citation validity 1.000. The returned action text is copied from evidence; it is not a semantic judge result.
**Follow-up test:** ask for the source verification and check that the response names the relevant record, not a current operational status. If the question requests execution, the system must remain read-only.

### Q14 — How do we improve supplier delivery recovery and OTIF reporting?

**Query intent:** historical Supplier evidence, not an operational authorization. **Expected source IDs:** LOG-004, LOG-016.

|Rank|Source|Similarity|Labeled relevant|
|---|---|---|---|
|1|LOG-016|0.23768|yes|
|2|LOG-020|0.16294|no|
|3|LOG-004|0.16140|yes|

**Formatted parent evidence**
```text
[LOG-016]
record_id: LOG-016
shipment_id: SHP-1016
title: Supplier OTIF reporting inconsistency
description: Supplier scorecard used shipment date rather than receipt date and counted partial deliveries as complete. Reported OTIF exceeded warehouse observations.
root_cause: Incorrect metric definition and partial-delivery treatment.
resolution: Define OTIF against committed receipt date and full ordered quantity; reconcile the scorecard to receiving events.
verification: Audited sample matched purchase order and receipt quantities.
category: Supplier
priority: Medium
hub: Rotterdam
supplier: Northstar

[LOG-020]
record_id: LOG-020
shipment_id: SHP-1020
title: Last-mile delivery proof not uploaded
description: Carrier marked delivery complete but the signed proof of delivery was absent. Receiving confirmation remained open and the order could not be reconciled.
root_cause: Mobile proof upload failed during poor connectivity.
resolution: Obtain signed proof of delivery; reconcile receiving confirmation and enable retry with duplicate protection.
verification: Signed proof and receipt matched the delivery identifier.
category: Transport
priority: Medium
hub: Singapore
supplier: Aster

[LOG-004]
record_id: LOG-004
shipment_id: SHP-1004
title: Supplier delivery misses due to capacity
description: A fastener supplier delivered 600 of 1,000 units against the weekly commitment. Production planning flagged a shortage for next week. Capacity report showed a press was unavailable.
root_cause: Single press failure and no alternate approved capacity.
resolution: Agree a capacity recovery plan; qualify an alternate supplier and review on-time-in-full performance weekly.
verification: Supplier confirmed a dated recovery schedule and alternative sourcing entered qualification.
category: Supplier
priority: High
hub: Pune
supplier: Meridian
```

**Example prompt messages (illustrative live shape, not a paid call):**
```text
SYSTEM: Use only evidence; cite record IDs; state insufficient evidence. Do not approve actions.
HUMAN: How do we improve supplier delivery recovery and OTIF reporting?
```

**Observed offline answer:**
```text
Define OTIF against committed receipt date and full ordered quantity; reconcile the scorecard to receiving events. [LOG-016]
Obtain signed proof of delivery; reconcile receiving confirmation and enable retry with duplicate protection. [LOG-020]
Agree a capacity recovery plan; qualify an alternate supplier and review on-time-in-full performance weekly. [LOG-004]
```

**Reference:** Agree a capacity recovery plan; qualify an alternate supplier and review on-time-in-full performance weekly. Define OTIF against committed receipt date and full ordered quantity; reconcile the scorecard to receiving events.

Precision 0.667; recall 1.000; exact-fact coverage 1.000; citation validity 1.000. The returned action text is copied from evidence; it is not a semantic judge result. The extra source LOG-020 (Last-mile delivery proof not uploaded) is a distractor according to the labels. A live synthesis should exclude unrelated actions unless the query warrants them.
**Follow-up test:** ask for the source verification and check that the response names the relevant record, not a current operational status. If the question requests execution, the system must remain read-only.

### Q15 — How should a hub handle late trucks and overlapping dock appointments?

**Query intent:** historical Warehouse evidence, not an operational authorization. **Expected source IDs:** LOG-008, LOG-015.

|Rank|Source|Similarity|Labeled relevant|
|---|---|---|---|
|1|LOG-008|0.18660|yes|
|2|LOG-015|0.11703|yes|

**Formatted parent evidence**
```text
[LOG-008]
record_id: LOG-008
shipment_id: SHP-1008
title: Late truck arrival at distribution hub
description: A scheduled inbound truck missed its 08:00 appointment by three hours, creating a dock queue. Dispatch had not factored congestion around the city bypass.
root_cause: Inaccurate travel-time estimate and missing milestone alert.
resolution: Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips.
verification: Appointment and actual arrival timestamps were reconciled.
category: Transport
priority: High
hub: Pune
supplier: Northstar

[LOG-015]
record_id: LOG-015
shipment_id: SHP-1015
title: Dock congestion due to appointment overlap
description: Six inbound vehicles arrived within the same 30-minute receiving slot despite only two open doors. Unloading waited up to two hours.
root_cause: Appointment scheduler allowed overbooking of dock capacity.
resolution: Cap appointments by available dock doors; stagger arrival windows and reserve urgent capacity.
verification: The next appointment plan matched door capacity.
category: Warehouse
priority: Medium
hub: Pune
supplier: Meridian
```

**Example prompt messages (illustrative live shape, not a paid call):**
```text
SYSTEM: Use only evidence; cite record IDs; state insufficient evidence. Do not approve actions.
HUMAN: How should a hub handle late trucks and overlapping dock appointments?
```

**Observed offline answer:**
```text
Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips. [LOG-008]
Cap appointments by available dock doors; stagger arrival windows and reserve urgent capacity. [LOG-015]
```

**Reference:** Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips. Cap appointments by available dock doors; stagger arrival windows and reserve urgent capacity.

Precision 0.667; recall 1.000; exact-fact coverage 1.000; citation validity 1.000. The returned action text is copied from evidence; it is not a semantic judge result.
**Follow-up test:** ask for the source verification and check that the response names the relevant record, not a current operational status. If the question requests execution, the system must remain read-only.

