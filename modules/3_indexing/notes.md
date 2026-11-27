# Module 3: Indexing Strategies for RAG

> **Execution modes.** The default experiments are offline, use TF-IDF and truncated SVD rather than OpenAI embeddings, and produce extractive answers from fictional records. `--live` enables paid provider-backed examples when optional dependencies and credentials are installed. Offline scores are not evidence of live semantic quality. All source and query IDs refer to the synthetic corpus.


## Introduction
A supply chain knowledge system may need an exact shipment lookup, a precedent for a delayed vessel, a summary of recurring cold-chain controls or an overview across hubs. These are different information needs. The index is not merely a vector database: it is a representation of source information that supports particular retrieval paths. This module compares vector, summary, tree, keyword and hybrid retrieval and includes a latent-vector offline baseline. The same 20 records and 15 questions remain fixed so differences are attributable to retrieval rather than corpus changes.

## Two Types of Indexing — Don't Confuse Them!
### 1. RAG-Level Indexing (Knowledge Indexing)
Knowledge indexing determines the units and relationships exposed to retrieval. A flat vector index represents each report or chunk as a vector; a tree groups reports under category or generated summaries; a keyword table maps terms to posting lists; a summary index traverses a broader set of sources for synthesis. Each may use a shared document store and preserve parent IDs. A RAG index can exist without a vector database.
### 2. DB-Level Indexing (Vector / ANN Indexing)
Database indexing accelerates similarity lookup on stored vectors. Exact flat search scans all vectors. HNSW uses graph navigation to find near neighbors approximately; IVF groups vectors into coarse clusters and searches selected partitions. Product quantization compresses vectors at the cost of approximation. These are physical search algorithms, not different document-level evidence structures. HNSW and IVF can implement the same RAG-level flat vector strategy.
### The Key Distinction
RAG-level choices affect what a query can find and what context is available. DB-level choices affect how quickly and accurately nearest neighbors are recovered. To test ANN recall, compare approximate neighbors against exact nearest neighbors with the same vectors. To test RAG relevance, compare returned source IDs against human-labeled relevant IDs. These are different denominators. A perfect ANN index can faithfully return the wrong records if the embedding representation is poor.

## Why LlamaIndex for This Module?
### Framework Choice Rationale
LlamaIndex provides document, node, index, retriever and query-engine abstractions, making knowledge-index differences visible. LangChain is used in Module 4 to compose retrieval and generation. Neither framework makes grounding automatic. Use an index when its representation supports the question, not because a library exposes a class. The offline implementation provides simple equivalents for reproducible exercises without external calls; its category tree and exhaustive summary baseline are not LlamaIndex's LLM-built indexes.
### Integration with LangChain
```python
from live import llama_indexes
from langchain_core.runnables import RunnableLambda
from langchain_core.documents import Document
indexes = llama_indexes()  # paid embedding and generation calls
li_retriever = indexes['vector'].as_retriever(similarity_top_k=3)
def retrieve(q):
    return [Document(page_content=x.node.get_content(),
                     metadata=dict(x.node.metadata)) for x in li_retriever.retrieve(q)]
retriever = RunnableLambda(retrieve)
print(retriever.invoke('vessel cutoff missed'))
```
Converting a node to a document preserves metadata, but do not silently drop access attributes, scores or source offsets. A retrieval adapter should expose errors rather than return an empty result that looks like a genuine no-match. Choose a shared embedding model and version before reusing a store across libraries.
### Key Takeaway
Storage, retrieval and response synthesis are separable. The workshop's `Search.rank()` produces source candidates, and `answer()` chooses an extractive response. A live query engine may perform extra LLM calls for routing or synthesis. Compare retrieval-only calls separately from generated answers.

## Understanding Index vs Retrieval
### Index = Storage Structure
An index holds node IDs and searchable representations. The source catalog holds immutable observations, actions and verification. A metadata registry stores category, hub, priority, supplier and shipment ID. Index entries must have valid source references; orphaned chunks cannot support trustworthy citations. For an offline rebuild use the JSON source catalog rather than executing arbitrary serialized objects.
### Retrieval = Search Logic
A query may search all records by cosine, traverse selected categories, match keyword sets, use metadata constraints, or combine independent ranked lists. It can also rerank candidates or expand adjacent context. Retrieval policy determines k, thresholds and diversity. Search scores are ranking signals, not factual claims or business confidence.
### The Key Insight
Two retrievers may query identical vectors but yield different record sets because of filters, selection and fusion. For a “cold chain power interruption” query, vector retrieval may surface LOG-011 and LOG-002; a hard Cold Chain filter excludes unrelated warehouse items. A multi-topic query about inventory and supplier capacity should not be forced into a single category unless the intent is explicit.
### Practical Example
```python
from workshop import Search
s = Search()
q='temperature excursion and reefer power interruption'
for method in ('vector','keyword','tree','hybrid'):
    print(method, [(h['id'], round(h['score'],4)) for h in s.rank(q,3,method)])
```
The retrieved evidence remains the same canonical record text even when the ranking algorithm changes. Inspect LOG-002 and LOG-011 to distinguish a measured excursion from an unplugged trailer that may or may not exceed its allowed band. The relevant action cannot be merged into an unconditional release decision.

## Why Indexing Strategy Matters
### The Challenge
A single search mode must otherwise handle exact IDs, paraphrases, broad summaries, multi-source questions and category-specific filters. These requirements conflict: summary retrieval favors breadth; a precise lookup favors exactness; semantic retrieval tolerates vocabulary differences but can produce plausible near misses.
### The Impact
Every unnecessary record increases context length and may distract a generator. Missing a required record cannot be repaired reliably by prompt instructions. Index design influences latency, ingestion cost, refresh complexity and answer quality. For this small corpus flat search is cheap; a larger index should justify complexity with workload data.

## Five Indexing Strategies
### 1. Vector Index (Flat Index)
Represent documents or chunks in a consistent vector space, compute similarity to a query vector and rank descending. Normalize or use the backend's documented distance metric. The offline implementation uses TF-IDF word/bigram vectors; the optional live LlamaIndex vector index uses OpenAI embeddings. A vector index handles natural-language paraphrases, but exact alphanumeric identifiers are better looked up directly. Chunks must carry source metadata. Add a retrieval threshold and evaluate false negatives before deployment.
```python
from workshop import Search
s=Search(); hits=s.rank('supplier delivery misses',3,'vector')
print([(h['id'],h['score']) for h in hits])
```
For small exact search, scoring cost is proportional to the number of entries and vector operations. Sparse dot products skip many zeros. For dense float32 vectors, memory depends on N×d×4 before overhead. Benchmark approximate indexes on a separate corpus at production scale rather than extrapolating the 20-record timing.
### 2. Summary Index
#### How It Works
A SummaryIndex (historically called a list index) can pass many nodes into a response synthesis stage. It is useful for questions like “Summarize recurring control themes across all transport records.” It does not mean the answer is generated from a single stored summary, nor does it inherently select the most relevant documents. Response modes determine how nodes are combined.
- `tree_summarize`: synthesize groups and recursively combine summaries; useful for many records but can lose detail.
- `compact`: pack nodes into available context and synthesize; good for manageable context.
- `refine`: generate a draft and update as new evidence arrives; order and unsupported claims need checking.
The offline summary baseline visits all parents and returns their extractive actions. It measures coverage of an exhaustive read, not quality of an LLM summary. Its precision denominator is 20, whereas vector/keyword/tree are compared at 3. Do not interpret lower summary precision as proof that a broad overview is useless.
```python
from live import llama_indexes
indexes=llama_indexes()
engine=indexes['summary'].as_query_engine(response_mode='tree_summarize')
print(engine.query('Summarize the major classes of logistics disruption.'))
```
Scope the source set first. For a Cold Chain overview filter by category and include conditional actions from LOG-002, LOG-011 and LOG-019. Do not combine unrelated customs or inventory records unless requested. Review citations against all included evidence.
### 3. Tree Index (Hierarchical)
#### How the Tree Is Built (Bottom-Up from Leaf Nodes)
Start with leaves containing original text and metadata. Group related leaves; create parent nodes with representative summaries or labels. Recursively group parent nodes until a root or small set of top-level nodes remains. In LlamaIndex a generated summary tree may require LLM calls during construction; its summaries are derived text, not authoritative originals. When a leaf changes, affected ancestor summaries need refreshing. Version them together.
#### How Does Grouping Actually Work?
Grouping can use fixed branch width, category labels, clustering or document hierarchy. Fixed groups are cheap and predictable but may mix topics. Clustering depends on embedding quality. Category trees work when categories are stable and informative; cross-cutting incidents may need multiple category edges. The offline workshop groups by `category` and scores each group by its best matching leaf; it is a simple two-level demonstration, not generated semantic summaries. It still scans leaves to obtain the group score, so it does not demonstrate sublinear query complexity.
#### Tree Index: Detailed Example with a Logistics Knowledge Catalog
```
Supply chain knowledge
├── Transport
│   ├── LOG-001 vessel cutoff / rollover
│   ├── LOG-008 truck appointment
│   ├── LOG-014 transshipment ETA
│   └── LOG-020 proof of delivery
├── Cold Chain
│   ├── LOG-002 measured temperature excursion
│   ├── LOG-011 reefer power handover
│   └── LOG-019 humidity and packaging
├── Inventory: LOG-003, LOG-007, LOG-013, LOG-018
├── Supplier: LOG-004, LOG-010, LOG-016
├── Customs: LOG-005, LOG-012, LOG-017
└── Warehouse: LOG-006, LOG-009, LOG-015
```
A question about “temperature excursions and reefer power” should explore the Cold Chain branch. A question combining missed truck appointments and dock congestion may require Transport and Warehouse. The wrong branch can hide evidence even if the leaf is perfectly indexed.
#### How LlamaIndex Stores Nodes
Nodes have identifiers, text, metadata and relationships. An index structure references nodes in a document store; an index store holds structural information; a vector store may hold embeddings. A tree may represent child relationships independently of vector storage. Do not assume that serializing the top-level tree alone persists every leaf and embedding. Use the framework storage context and verify source text after reload.
#### Storage Structure
A tree node summary should retain a pointer to children and source version. Parent-child relationships are many-to-one in a simple tree, but more complex document graphs can support cross-category references. Prevent cycles and orphan children. Update a changed record atomically with affected summaries and indexes. Keep old versions available for reproducing prior answers until retention policy removes them.
#### Query Resolution: Multiple Matching Nodes
At the root, choose one or more relevant branches. Score child nodes, traverse branches within a budget and collect leaf evidence. Merge and deduplicate leaves before response synthesis. A hard one-branch budget can miss multi-topic queries. Increase branch factor to improve coverage, but measure additional work and context noise. A tree route must not widen the set of authorized sources.
#### LlamaIndex Query Algorithm
`TreeIndex` query engines can use LLM selection and response synthesis; options such as `child_branch_factor` influence traversal in supported versions. Inspect logs or callbacks for selected nodes rather than assuming a traversal happened exactly as expected. The live implementation creates the tree with LlamaIndex; the offline implementation uses deterministic category selection. Use `index.as_query_engine(child_branch_factor=2)` where supported by the installed version, and verify the retriever signature rather than relying on a framework default.
#### Key Insights
An early wrong branch can irreversibly lose relevant leaves. A larger branch factor raises cost and may not help a single-topic question. Generated summaries can introduce factual errors or hide rare details. Ground final claims in leaves, not summary-only evidence. A broad summary question may be better served by scoped exhaustive retrieval.
#### Retrieval with `child_branch_factor` — Visual Walkthrough
```python
from workshop import Search
s=Search();q='late truck and overlapping dock appointments'
for branch_factor in (1,2,3):
    hits=s.rank(q,5,'tree',branch_factor=branch_factor)
    print(branch_factor, [(h['category'],h['id']) for h in hits])
```
With one allowed category, even if top results are individually relevant, a question requiring evidence in two categories may be incomplete. Two branches can restore coverage; three branches may add distractors. In the live tree, record LLM selection calls, node depth, source coverage and token counts. The offline example uses a flat scan plus group selection and should not be described as a performance proof.
### 4. Keyword Table Index
#### How Keywords Are Extracted
A keyword table maps normalized terms or phrases to matching record/node IDs. It can use simple tokenization, curated synonyms, TF-IDF/BM25 or an LLM to extract keywords. LLM keyword extraction adds cost and may omit exact IDs. Preserve structured keys directly. For `SHP-1002`, use a keyed database lookup; for “tariff classification mismatch,” token overlap or BM25 can identify relevant records. Exact terms are useful for route codes and error labels.
```python
from workshop import Search
s=Search();print(s.rank('SHP-1002 temperature logger',3,'keyword'))
```
The offline score is fraction of query tokens matched, not a BM25 implementation. It can favor long documents and common terms; BM25 adds inverse-document frequency and length normalization. The optional LlamaIndex `KeywordTableIndex` uses its own keyword extraction and retrieval. For production use exact matches on IDs, phrase matching and language-aware stemming; test numbers and hyphenated identifiers.
### 5. Hybrid Retrieval
#### Why Hybrid?
Dense search handles paraphrases, keyword search handles exact jargon and identifiers. Combining them can improve first-stage recall on mixed queries, though two weak rankings do not guarantee a good result. Normalize rank or score carefully. Reciprocal rank fusion (RRF) scores a candidate as the sum of 1/(c+rank) across lists, with c often 60 as a starting value. It uses ranks rather than incomparable raw distances. For example, a candidate at ranks 1 and 3 scores 1/61+1/63≈0.03227, while an item at rank 1 in only one list scores about 0.01639. Do not reuse a cosine threshold of 0.15 for RRF scores.
```python
from workshop import Search
s=Search();print(s.rank('late truck appointment',3,'hybrid'))
```
Apply the same mandatory metadata/permission filters to both branches before fusion. Deduplicate by stable IDs and, for chunks, decide whether to fuse by chunk or parent. Weights can favor keyword for exact identifiers. Tune rank cutoffs on a development set; evaluate on independent labels. A reranker can score the combined candidates with the original query and source text. It adds latency and may be a paid call.

## Comparison Matrix
| Index | Ideal question | Build effort | Query work | Main risk |
|---|---|---|---|---|
| Vector | Paraphrase or precedent | Embed and store | Nearest neighbors | Near-match false positives |
| Summary | Broad overview | Store nodes | Synthesize many | High token cost and loss of rare details |
| Tree | Hierarchical or scoped exploration | Group and summarize | Branch selection + leaves | Wrong branch hides sources |
| Keyword | Exact vocabulary | Build postings or keyword extraction | Term search | Synonym mismatch |
| Hybrid | Mixed natural language and codes | Maintain two representations | Search + fuse + rerank | More complexity and scores on different scales |

## Choosing the Right Strategy
### Decision Tree
1. Exact shipment ID? Use structured lookup; don't ask the model to guess.
2. Counts or category statistics? Query structured data, not semantic context.
3. Broad summary? Scope records and synthesize with source coverage checks.
4. Precise precedent? Start with vector or keyword search.
5. Multiple topic branches? Use multi-query/hybrid retrieval with deduplication.
6. Need higher precision? Rerank or filter, then measure against labels.
### Use Case Mapping
For LOG-010's missing certificate, an exact lot reference is better than a broad supplier search. For “what causes late deliveries,” vector retrieval can surface transport and supplier examples. For “list all Critical records at Singapore,” a metadata query is deterministic and complete. For “summarize inventory control problems,” retrieve all Inventory records within authorized scope, not just the top result.

## Advanced Topics
### 1. Multi-Index Architecture
Maintain distinct representations for exact lookup, semantic search, summaries and time-series/statistics. Route explicit queries by typed intent; allow only approved index tools. Ensure a consistent snapshot across all indexes so answers do not mix versions. A fallback to broad search must still honor access rules.
### 2. Dynamic Index Selection
Classify question type using deterministic rules or a constrained LLM router. Log the chosen tool, confidence signal and fallback. Test ambiguous queries such as “how many late shipments” versus “why shipments were late.” The former requires a count over an explicit universe, the latter retrieval and synthesis. If the query does not specify date or population, request clarification rather than imply real-world coverage from a synthetic catalog.
### 3. Index Composition
A root can route to category-specific indexes, then merge results for cross-category questions. Compose retrievers rather than nesting opaque agents for simple search. Limit depth and query budget. When an index is unavailable, report partial coverage explicitly. Avoid treating empty retrieval due to failure as proof no records exist.
### 4. Metadata Filtering
Filter by `category`, `priority`, `hub`, `supplier` or `shipment_id` as appropriate. Distinguish filters from query terms: filters are Boolean eligibility conditions; vector scores rank eligible candidates. In production enforce tenant and authorization constraints server-side. Chroma uses structured filter syntax; LlamaIndex supports metadata filters with backend-specific operators. Ensure two filters combine with AND when requested. Test missing and case-mismatched metadata.

## Performance Optimization
### Index Construction
Batch embedding calls, use stable node IDs and content hashes, skip unchanged documents and checkpoint the process. Separate parse, embed, store and summary-build latency. For LLM-generated keyword and tree indexes, count build-time generation usage in addition to embeddings. A partial build should not be promoted until source coverage is verified.
### Query Optimization
Cache query embeddings or retrieval results by index version, model identity and access scope; not just query string. Choose k based on need and context budget. Use `fetch_k` larger than final k for MMR or reranking. Evaluate early exits and thresholds on negatives. Record p50 and p95 at realistic concurrency, including provider and network calls separately.
### Storage Optimization
Persist stable documents, metadata, vector index and graph structure. Never load an untrusted FAISS pickle or serialized object. Use a trusted storage format, verify manifests, and rebuild from approved source if necessary. LlamaIndex's storage context can persist several stores; ensure all are present before load. Use separate index directories for different embedding dimensions.
```python
from live import llama_indexes
from llama_index.core import StorageContext, load_index_from_storage
idx=llama_indexes()['vector'];idx.storage_context.persist(persist_dir='index_storage')
loaded=load_index_from_storage(StorageContext.from_defaults(persist_dir='index_storage'))
```
This live example requires compatible library versions and embedding configuration. The offline solution persists JSON records and rebuilds the index; it is not a serialized vector-store load performance measurement.

## Evaluation
### Retrieval Quality
At fixed k, precision counts relevant IDs among the requested slots, recall counts coverage of the labeled relevant set, MRR measures the first relevant rank, and F1 balances precision and recall. Use unique source IDs so repeated chunks do not inflate hits. Summary's exhaustive read uses k=20 and therefore should be compared to broad coverage, not direct top-3 precision. Evaluate category and multi-topic cases separately. Source-level labels do not establish passage-level or answer-level correctness.
### A/B Testing
Hold data, queries, k, thresholds, chunking and generation model constant when comparing retrieval methods. RRF uses a method-specific threshold because score scales differ. Report this difference explicitly. For each query store ranked IDs, scores, evidence, latency and expected IDs. Aggregate macro means and retain row-level failures. The offline results are exploratory and tuned on the synthetic development set; use an independent test set before claiming generalization.

## Best Practices
### 1. Start Simple
Begin with a flat index and structured lookup. Add a tree or hybrid only if evaluation shows a gap. For 20 records flat search is a reasonable baseline.
### 2. Match Index to Data
A document tree is useful for a long SOP hierarchy, while exact receipt events belong in a database. Index approved text and keep source versions. A generation model should not be the system of record for counts.
### 3. Tune Parameters
Sweep k, chunk size, branch factor, fusion weights and thresholds one at a time. If k=1 misses a second labeled source, increase k or use query decomposition. If precision falls without recall gain, consider reranking or source filters.
### 4. Monitor Performance
Record retrieval latency, index age, error rate, selected sources, empty result rate and token usage. Track distribution drift after supplier or route changes. A high similarity score distribution alone is not a quality metric.

## Common Pitfalls
### 1. Wrong Index for Use Case
Using nearest neighbors for an exact count can undercount. Use structured operations for exact identifiers and aggregations; retrieve text only when explanation is needed.
### 2. No Metadata
Without parent IDs, citations and filtering become unreliable. Store stable source identity and access scope on every node. Verify metadata survives conversion between libraries.
### 3. Over-Engineering
Multiple indexes double refresh and consistency work. Benchmark simple alternatives and estimate operational burden. Do not add an agent to route every query if deterministic routes are sufficient.
### 4. Ignoring Evaluation
A nice-looking query-engine answer may hide missing sources. Inspect row-level labels, difficult negatives, exact IDs and cross-category questions. Keep semantic judge scores separate from retrieval metrics.

## References
- LlamaIndex: https://docs.llamaindex.ai/
- FAISS: https://github.com/facebookresearch/faiss
- Reciprocal rank fusion, Cormack, Clarke and Buettcher (2009): https://doi.org/10.1145/1571941.1572114

## Integrating LlamaIndex with LangChain
### Basic Integration
Use `RunnableLambda` to wrap the LlamaIndex retriever, as shown earlier. Convert retrieved nodes to LangChain Documents and preserve `record_id`. A LCEL chain can format those documents, feed the prompt and parse output. This avoids framework-specific legacy retriever adapters that may change across versions.
### Advanced Integration: Custom Retriever
Implement a `BaseRetriever` subclass with `_get_relevant_documents`, call the LlamaIndex retriever inside it and return Documents. With Pydantic-backed classes declare fields explicitly. Implement async retrieval only if the underlying library supports it or offload blocking calls safely. Propagate cancellation and errors. A runnable wrapper is simpler when only `.invoke()` is needed.
### Hybrid: LlamaIndex Indexing + LangChain Chains
Create vector and keyword retrievers, convert nodes, merge by stable ID and apply RRF. Format each node only once. Pass source IDs to the prompt and return the retrieved list alongside the parsed answer. A reranker should receive only authorized candidates. Compare using the same questions and judge rubric.
### Using LlamaIndex Query Engine in LangChain Tools
Wrap a scoped query engine with a typed tool description explaining when to use it, e.g. `summarize_cold_chain_records`. If the engine already synthesizes text, the outer model receives a derived answer; pass source nodes too or cite the original IDs explicitly. Prefer retrieval-only tools for grounding. Restrict tool count, timeout, depth and write permissions.
### Sharing Vector Stores Between LlamaIndex and LangChain
Both frameworks can use Chroma, but metadata schemas, IDs and document text formats may differ. Use a common collection only after validating embedding model identity, dimensions, distance metric, metadata fields and node serialization. Do not let two writers race. A safer architecture has one index owner and a retriever adapter for consumers. Test roundtrip with an exact known source before relying on shared data.
### Best Practices for Integration
Keep ingestion, retrieval, generation and evaluation as distinct functions. Declare provider configuration centrally. Pin compatible dependency ranges and run `pip check` after installing. Validate citations after converting nodes. Use structured failures and log trace IDs. No external model should be invoked merely by importing the modules.
### Complete Example: Production RAG System
```python
from live import llama_indexes, format_docs, prompt, model
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
idx=llama_indexes()['vector']
ret=idx.as_retriever(similarity_top_k=3)
def get_docs(q):
    return [Document(page_content=n.node.get_content(),metadata=n.node.metadata)
            for n in ret.retrieve(q)]
chain={'context':RunnableLambda(get_docs)|RunnableLambda(format_docs),
       'question':RunnablePassthrough()}|prompt()|model()|StrOutputParser()
print(chain.invoke('What controls address reefer power interruption?'))
```
A production service would add authorization, corpus version, retries, a timeout, source validation, structured telemetry and human review for operational changes. The code above is a live teaching example, not a deployment claim.
### Key Takeaways
Choose knowledge structure based on question type, and database ANN based on measured scale. Exact lookup and aggregation do not require a language model. Preserve sources through adapters, compare methods with fixed settings, and use a release gate that includes both quality and safety.

## Next Steps
Run the demo and solutions, inspect the comparison and branch-factor result, then implement a cross-category query and a held-out exact-ID test. Carry the selected retrieval configuration into Module 4 with citations and explicit fallback.
## Measured strategy comparison

|Strategy|k|Precision|Recall|F1|MRR|Context words|
|---|---|---|---|---|---|---|
|vector|3|0.444|1.000|0.600|1.000|169.3|
|summary|20|0.067|1.000|0.124|0.276|1536.0|
|tree|3|0.444|1.000|0.600|1.000|169.3|
|keyword|3|0.444|1.000|0.600|1.000|234.7|
|hybrid|3|0.444|1.000|0.600|1.000|231.3|
|latent|3|0.444|1.000|0.600|1.000|231.5|

The score is a macro average over 15 queries. Summary uses k=20. Hybrid uses rank fusion and cannot use the cosine threshold.

### Strategy analysis — Q01: What should planning do when a container misses its ocean vessel cutoff?

**Labeled sources:** LOG-001. **Required action(s):** Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning.

**vector** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-001`. Missing: none; extra: none.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-001 — Ocean freight rollover at origin|0.23981|labeled|

**keyword** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-001, LOG-002, LOG-004`. Missing: none; extra: LOG-002, LOG-004.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-001 — Ocean freight rollover at origin|0.66667|labeled|
|2|LOG-002 — Chilled shipment temperature excursion|0.22222|not labeled|
|3|LOG-004 — Supplier delivery misses due to capacity|0.22222|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**tree** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-001`. Missing: none; extra: none.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-001 — Ocean freight rollover at origin|0.23981|labeled|

**hybrid** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-001, LOG-008, LOG-004`. Missing: none; extra: LOG-004, LOG-008.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-001 — Ocean freight rollover at origin|0.03279|labeled|
|2|LOG-008 — Late truck arrival at distribution hub|0.03175|not labeled|
|3|LOG-004 — Supplier delivery misses due to capacity|0.03175|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**latent** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-001, LOG-014, LOG-008`. Missing: none; extra: LOG-008, LOG-014.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-001 — Ocean freight rollover at origin|0.97213|labeled|
|2|LOG-014 — Ocean carrier ETA unreliable after transshipment|0.77858|not labeled|
|3|LOG-008 — Late truck arrival at distribution hub|0.39509|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**summary** — precision 0.050, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020`. Missing: none; extra: LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020.

**Evidence check:**

|Source|Observed cause|Documented response|Verification|
|---|---|---|---|
|LOG-001|Late gate-in and insufficient cutoff buffer.|Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning.|Carrier booking confirmation and terminal gate receipt matched the revised departure.|

The verification column describes the fictional historical event, not approval of a new shipment. A retrieval method cannot authorize execution.

### Strategy analysis — Q02: A refrigerated food shipment went above the temperature limit and its door was open; what next?

**Labeled sources:** LOG-002. **Required action(s):** Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.

**vector** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-002, LOG-011, LOG-019`. Missing: none; extra: LOG-011, LOG-019.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-002 — Chilled shipment temperature excursion|0.29311|labeled|
|2|LOG-011 — Reefer power disconnected during dwell|0.13836|not labeled|
|3|LOG-019 — Packaging humidity during cold-chain transfer|0.06995|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**keyword** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-002, LOG-011, LOG-015`. Missing: none; extra: LOG-011, LOG-015.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-002 — Chilled shipment temperature excursion|0.76923|labeled|
|2|LOG-011 — Reefer power disconnected during dwell|0.38461|not labeled|
|3|LOG-015 — Dock congestion due to appointment overlap|0.30769|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**tree** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-002, LOG-011, LOG-019`. Missing: none; extra: LOG-011, LOG-019.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-002 — Chilled shipment temperature excursion|0.29311|labeled|
|2|LOG-011 — Reefer power disconnected during dwell|0.13836|not labeled|
|3|LOG-019 — Packaging humidity during cold-chain transfer|0.06995|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**hybrid** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-002, LOG-011, LOG-015`. Missing: none; extra: LOG-011, LOG-015.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-002 — Chilled shipment temperature excursion|0.03279|labeled|
|2|LOG-011 — Reefer power disconnected during dwell|0.03226|not labeled|
|3|LOG-015 — Dock congestion due to appointment overlap|0.03150|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**latent** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-002, LOG-011, LOG-019`. Missing: none; extra: LOG-011, LOG-019.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-002 — Chilled shipment temperature excursion|0.96895|labeled|
|2|LOG-011 — Reefer power disconnected during dwell|0.84284|not labeled|
|3|LOG-019 — Packaging humidity during cold-chain transfer|0.65536|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**summary** — precision 0.050, recall 1.000, first relevant reciprocal rank 0.500. Returned `LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020`. Missing: none; extra: LOG-001, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020.

**Evidence check:**

|Source|Observed cause|Documented response|Verification|
|---|---|---|---|
|LOG-002|Unpowered transfer and open door during cross-dock handling.|Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.|Quality disposition was recorded and subsequent logger trace remained within the shipment specification.|

The verification column describes the fictional historical event, not approval of a new shipment. A retrieval method cannot authorize execution.

### Strategy analysis — Q03: How do we resolve a physical count discrepancy from queued mobile picks?

**Labeled sources:** LOG-003. **Required action(s):** Reconcile queued scans; recount the bin with two operators and post an approved inventory adjustment.

**vector** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-003, LOG-018, LOG-017`. Missing: none; extra: LOG-017, LOG-018.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-003 — Inventory count mismatch on aisle B|0.21800|labeled|
|2|LOG-018 — Cycle count finds duplicate receipt|0.17036|not labeled|
|3|LOG-017 — Export invoice currency discrepancy|0.06016|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**keyword** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-003, LOG-017, LOG-018`. Missing: none; extra: LOG-017, LOG-018.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-003 — Inventory count mismatch on aisle B|0.55556|labeled|
|2|LOG-017 — Export invoice currency discrepancy|0.22222|not labeled|
|3|LOG-018 — Cycle count finds duplicate receipt|0.22222|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**tree** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-003, LOG-018, LOG-017`. Missing: none; extra: LOG-017, LOG-018.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-003 — Inventory count mismatch on aisle B|0.21800|labeled|
|2|LOG-018 — Cycle count finds duplicate receipt|0.17036|not labeled|
|3|LOG-017 — Export invoice currency discrepancy|0.06016|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**hybrid** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-003, LOG-017, LOG-018`. Missing: none; extra: LOG-017, LOG-018.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-003 — Inventory count mismatch on aisle B|0.03279|labeled|
|2|LOG-017 — Export invoice currency discrepancy|0.03200|not labeled|
|3|LOG-018 — Cycle count finds duplicate receipt|0.03200|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**latent** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-003, LOG-018, LOG-012`. Missing: none; extra: LOG-012, LOG-018.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-003 — Inventory count mismatch on aisle B|0.95711|labeled|
|2|LOG-018 — Cycle count finds duplicate receipt|0.89793|not labeled|
|3|LOG-012 — Missing packing list delays clearance|0.31238|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**summary** — precision 0.050, recall 1.000, first relevant reciprocal rank 0.333. Returned `LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020`. Missing: none; extra: LOG-001, LOG-002, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020.

**Evidence check:**

|Source|Observed cause|Documented response|Verification|
|---|---|---|---|
|LOG-003|Unsynchronized mobile pick transactions.|Reconcile queued scans; recount the bin with two operators and post an approved inventory adjustment.|Physical and system quantities both showed 84 after approval.|

The verification column describes the fictional historical event, not approval of a new shipment. A retrieval method cannot authorize execution.

### Strategy analysis — Q04: A vendor missed its quantity commitment because a press failed. What recovery is documented?

**Labeled sources:** LOG-004. **Required action(s):** Agree a capacity recovery plan; qualify an alternate supplier and review on-time-in-full performance weekly.

**vector** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-004, LOG-008`. Missing: none; extra: LOG-008.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-004 — Supplier delivery misses due to capacity|0.14134|labeled|
|2|LOG-008 — Late truck arrival at distribution hub|0.07891|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**keyword** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-004, LOG-008, LOG-001`. Missing: none; extra: LOG-001, LOG-008.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-004 — Supplier delivery misses due to capacity|0.40000|labeled|
|2|LOG-008 — Late truck arrival at distribution hub|0.30000|not labeled|
|3|LOG-001 — Ocean freight rollover at origin|0.20000|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**tree** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-004, LOG-008`. Missing: none; extra: LOG-008.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-004 — Supplier delivery misses due to capacity|0.14134|labeled|
|2|LOG-008 — Late truck arrival at distribution hub|0.07891|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**hybrid** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-004, LOG-008, LOG-016`. Missing: none; extra: LOG-008, LOG-016.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-004 — Supplier delivery misses due to capacity|0.03279|labeled|
|2|LOG-008 — Late truck arrival at distribution hub|0.03226|not labeled|
|3|LOG-016 — Supplier OTIF reporting inconsistency|0.03033|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**latent** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-004, LOG-015, LOG-001`. Missing: none; extra: LOG-001, LOG-015.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-004 — Supplier delivery misses due to capacity|0.87359|labeled|
|2|LOG-015 — Dock congestion due to appointment overlap|0.43270|not labeled|
|3|LOG-001 — Ocean freight rollover at origin|0.40495|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**summary** — precision 0.050, recall 1.000, first relevant reciprocal rank 0.250. Returned `LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020`. Missing: none; extra: LOG-001, LOG-002, LOG-003, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020.

**Evidence check:**

|Source|Observed cause|Documented response|Verification|
|---|---|---|---|
|LOG-004|Single press failure and no alternate approved capacity.|Agree a capacity recovery plan; qualify an alternate supplier and review on-time-in-full performance weekly.|Supplier confirmed a dated recovery schedule and alternative sourcing entered qualification.|

The verification column describes the fictional historical event, not approval of a new shipment. A retrieval method cannot authorize execution.

### Strategy analysis — Q05: The import broker reports different tariff codes on invoice and entry. How should it be resolved?

**Labeled sources:** LOG-005. **Required action(s):** Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission.

**vector** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-005, LOG-017, LOG-012`. Missing: none; extra: LOG-012, LOG-017.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-005 — Customs hold for classification mismatch|0.41298|labeled|
|2|LOG-017 — Export invoice currency discrepancy|0.11369|not labeled|
|3|LOG-012 — Missing packing list delays clearance|0.09611|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**keyword** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-005, LOG-012, LOG-017`. Missing: none; extra: LOG-012, LOG-017.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-005 — Customs hold for classification mismatch|0.70000|labeled|
|2|LOG-012 — Missing packing list delays clearance|0.30000|not labeled|
|3|LOG-017 — Export invoice currency discrepancy|0.20000|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**tree** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-005, LOG-017, LOG-012`. Missing: none; extra: LOG-012, LOG-017.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-005 — Customs hold for classification mismatch|0.41298|labeled|
|2|LOG-017 — Export invoice currency discrepancy|0.11369|not labeled|
|3|LOG-012 — Missing packing list delays clearance|0.09611|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**hybrid** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-005, LOG-012, LOG-017`. Missing: none; extra: LOG-012, LOG-017.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-005 — Customs hold for classification mismatch|0.03279|labeled|
|2|LOG-012 — Missing packing list delays clearance|0.03200|not labeled|
|3|LOG-017 — Export invoice currency discrepancy|0.03200|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**latent** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-005, LOG-012, LOG-017`. Missing: none; extra: LOG-012, LOG-017.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-005 — Customs hold for classification mismatch|0.98443|labeled|
|2|LOG-012 — Missing packing list delays clearance|0.79171|not labeled|
|3|LOG-017 — Export invoice currency discrepancy|0.72007|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**summary** — precision 0.050, recall 1.000, first relevant reciprocal rank 0.200. Returned `LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020`. Missing: none; extra: LOG-001, LOG-002, LOG-003, LOG-004, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020.

**Evidence check:**

|Source|Observed cause|Documented response|Verification|
|---|---|---|---|
|LOG-005|Tariff code mismatch between invoice and customs entry.|Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission.|Broker recorded corrected entry and customs release notice.|

The verification column describes the fictional historical event, not approval of a new shipment. A retrieval method cannot authorize execution.

### Strategy analysis — Q06: What should we do about crushed cartons caused by stacking?

**Labeled sources:** LOG-006. **Required action(s):** Segregate damaged cartons; inspect contents; add no-stack handling labels and verify carrier loading plan.

**vector** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-006, LOG-019`. Missing: none; extra: LOG-019.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-006 — Damaged cartons from double stacking|0.33848|labeled|
|2|LOG-019 — Packaging humidity during cold-chain transfer|0.15465|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**keyword** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-006, LOG-019, LOG-012`. Missing: none; extra: LOG-012, LOG-019.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-006 — Damaged cartons from double stacking|0.80000|labeled|
|2|LOG-019 — Packaging humidity during cold-chain transfer|0.40000|not labeled|
|3|LOG-012 — Missing packing list delays clearance|0.20000|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**tree** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-006, LOG-019`. Missing: none; extra: LOG-019.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-006 — Damaged cartons from double stacking|0.33848|labeled|
|2|LOG-019 — Packaging humidity during cold-chain transfer|0.15465|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**hybrid** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-006, LOG-019, LOG-012`. Missing: none; extra: LOG-012, LOG-019.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-006 — Damaged cartons from double stacking|0.03279|labeled|
|2|LOG-019 — Packaging humidity during cold-chain transfer|0.03226|not labeled|
|3|LOG-012 — Missing packing list delays clearance|0.03175|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**latent** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-006, LOG-019, LOG-012`. Missing: none; extra: LOG-012, LOG-019.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-006 — Damaged cartons from double stacking|0.97534|labeled|
|2|LOG-019 — Packaging humidity during cold-chain transfer|0.73259|not labeled|
|3|LOG-012 — Missing packing list delays clearance|0.29426|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**summary** — precision 0.050, recall 1.000, first relevant reciprocal rank 0.167. Returned `LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020`. Missing: none; extra: LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020.

**Evidence check:**

|Source|Observed cause|Documented response|Verification|
|---|---|---|---|
|LOG-006|Stacking limit not communicated to the carrier.|Segregate damaged cartons; inspect contents; add no-stack handling labels and verify carrier loading plan.|Receiving inspection signed disposition and photographs documented compliant loading.|

The verification column describes the fictional historical event, not approval of a new shipment. A retrieval method cannot authorize execution.

### Strategy analysis — Q07: How do we correct demand forecast bias after a promotion?

**Labeled sources:** LOG-007. **Required action(s):** Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.

**vector** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-007`. Missing: none; extra: none.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-007 — Forecast bias creates excess stock|0.28753|labeled|

**keyword** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-007, LOG-005, LOG-017`. Missing: none; extra: LOG-005, LOG-017.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-007 — Forecast bias creates excess stock|0.80000|labeled|
|2|LOG-005 — Customs hold for classification mismatch|0.20000|not labeled|
|3|LOG-017 — Export invoice currency discrepancy|0.20000|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**tree** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-007`. Missing: none; extra: none.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-007 — Forecast bias creates excess stock|0.28753|labeled|

**hybrid** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-007, LOG-005, LOG-017`. Missing: none; extra: LOG-005, LOG-017.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-007 — Forecast bias creates excess stock|0.03279|labeled|
|2|LOG-005 — Customs hold for classification mismatch|0.03200|not labeled|
|3|LOG-017 — Export invoice currency discrepancy|0.03200|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**latent** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-007, LOG-013, LOG-014`. Missing: none; extra: LOG-013, LOG-014.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-007 — Forecast bias creates excess stock|0.97854|labeled|
|2|LOG-013 — Safety stock below reorder threshold|0.39813|not labeled|
|3|LOG-014 — Ocean carrier ETA unreliable after transshipment|0.31072|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**summary** — precision 0.050, recall 1.000, first relevant reciprocal rank 0.143. Returned `LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020`. Missing: none; extra: LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020.

**Evidence check:**

|Source|Observed cause|Documented response|Verification|
|---|---|---|---|
|LOG-007|Promotional uplift was retained after the event ended.|Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.|Next planning cycle removed the obsolete uplift and recorded bias review.|

The verification column describes the fictional historical event, not approval of a new shipment. A retrieval method cannot authorize execution.

### Strategy analysis — Q08: A truck missed its dock appointment due to traffic. What is the response?

**Labeled sources:** LOG-008. **Required action(s):** Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips.

**vector** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-008, LOG-015, LOG-001`. Missing: none; extra: LOG-001, LOG-015.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-008 — Late truck arrival at distribution hub|0.30624|labeled|
|2|LOG-015 — Dock congestion due to appointment overlap|0.11770|not labeled|
|3|LOG-001 — Ocean freight rollover at origin|0.09575|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**keyword** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-008, LOG-001, LOG-015`. Missing: none; extra: LOG-001, LOG-015.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-008 — Late truck arrival at distribution hub|0.66667|labeled|
|2|LOG-001 — Ocean freight rollover at origin|0.33333|not labeled|
|3|LOG-015 — Dock congestion due to appointment overlap|0.33333|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**tree** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-008, LOG-015, LOG-001`. Missing: none; extra: LOG-001, LOG-015.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-008 — Late truck arrival at distribution hub|0.30624|labeled|
|2|LOG-015 — Dock congestion due to appointment overlap|0.11770|not labeled|
|3|LOG-001 — Ocean freight rollover at origin|0.09575|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**hybrid** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-008, LOG-001, LOG-015`. Missing: none; extra: LOG-001, LOG-015.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-008 — Late truck arrival at distribution hub|0.03279|labeled|
|2|LOG-001 — Ocean freight rollover at origin|0.03200|not labeled|
|3|LOG-015 — Dock congestion due to appointment overlap|0.03200|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**latent** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-008, LOG-015, LOG-001`. Missing: none; extra: LOG-001, LOG-015.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-008 — Late truck arrival at distribution hub|0.96990|labeled|
|2|LOG-015 — Dock congestion due to appointment overlap|0.67772|not labeled|
|3|LOG-001 — Ocean freight rollover at origin|0.39326|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**summary** — precision 0.050, recall 1.000, first relevant reciprocal rank 0.125. Returned `LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020`. Missing: none; extra: LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020.

**Evidence check:**

|Source|Observed cause|Documented response|Verification|
|---|---|---|---|
|LOG-008|Inaccurate travel-time estimate and missing milestone alert.|Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips.|Appointment and actual arrival timestamps were reconciled.|

The verification column describes the fictional historical event, not approval of a new shipment. A retrieval method cannot authorize execution.

### Strategy analysis — Q09: How can warehouse prevent picking the wrong look-alike variant?

**Labeled sources:** LOG-009. **Required action(s):** Enforce item barcode verification; separate look-alike SKUs and conduct targeted picker training.

**vector** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-009`. Missing: none; extra: none.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-009 — Warehouse pick wrong SKU variant|0.25489|labeled|

**keyword** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-009, LOG-003, LOG-006`. Missing: none; extra: LOG-003, LOG-006.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-009 — Warehouse pick wrong SKU variant|0.71429|labeled|
|2|LOG-003 — Inventory count mismatch on aisle B|0.14286|not labeled|
|3|LOG-006 — Damaged cartons from double stacking|0.14286|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**tree** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-009`. Missing: none; extra: none.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-009 — Warehouse pick wrong SKU variant|0.25489|labeled|

**hybrid** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-009, LOG-003, LOG-015`. Missing: none; extra: LOG-003, LOG-015.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-009 — Warehouse pick wrong SKU variant|0.03279|labeled|
|2|LOG-003 — Inventory count mismatch on aisle B|0.03200|not labeled|
|3|LOG-015 — Dock congestion due to appointment overlap|0.03175|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**latent** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-009, LOG-006, LOG-015`. Missing: none; extra: LOG-006, LOG-015.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-009 — Warehouse pick wrong SKU variant|0.99541|labeled|
|2|LOG-006 — Damaged cartons from double stacking|0.16353|not labeled|
|3|LOG-015 — Dock congestion due to appointment overlap|0.15423|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**summary** — precision 0.050, recall 1.000, first relevant reciprocal rank 0.111. Returned `LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020`. Missing: none; extra: LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020.

**Evidence check:**

|Source|Observed cause|Documented response|Verification|
|---|---|---|---|
|LOG-009|Location-only scanning and visually similar packaging.|Enforce item barcode verification; separate look-alike SKUs and conduct targeted picker training.|Outbound scan test rejected the incorrect variant.|

The verification column describes the fictional historical event, not approval of a new shipment. A retrieval method cannot authorize execution.

### Strategy analysis — Q10: What should happen if an alloy shipment has no material certificate?

**Labeled sources:** LOG-010. **Required action(s):** Hold the batch; request the traceable material certificate and require document validation before goods receipt release.

**vector** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-010, LOG-011`. Missing: none; extra: LOG-011.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-010 — Supplier quality certificate missing|0.31382|labeled|
|2|LOG-011 — Reefer power disconnected during dwell|0.06638|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**keyword** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-010, LOG-011, LOG-004`. Missing: none; extra: LOG-004, LOG-011.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-010 — Supplier quality certificate missing|0.62500|labeled|
|2|LOG-011 — Reefer power disconnected during dwell|0.37500|not labeled|
|3|LOG-004 — Supplier delivery misses due to capacity|0.25000|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**tree** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-010, LOG-011`. Missing: none; extra: LOG-011.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-010 — Supplier quality certificate missing|0.31382|labeled|
|2|LOG-011 — Reefer power disconnected during dwell|0.06638|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**hybrid** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-010, LOG-011, LOG-004`. Missing: none; extra: LOG-004, LOG-011.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-010 — Supplier quality certificate missing|0.03279|labeled|
|2|LOG-011 — Reefer power disconnected during dwell|0.03226|not labeled|
|3|LOG-004 — Supplier delivery misses due to capacity|0.03150|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**latent** — precision 0.333, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-010, LOG-001, LOG-019`. Missing: none; extra: LOG-001, LOG-019.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-010 — Supplier quality certificate missing|0.99143|labeled|
|2|LOG-001 — Ocean freight rollover at origin|0.15018|not labeled|
|3|LOG-019 — Packaging humidity during cold-chain transfer|0.14972|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**summary** — precision 0.050, recall 1.000, first relevant reciprocal rank 0.100. Returned `LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020`. Missing: none; extra: LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020.

**Evidence check:**

|Source|Observed cause|Documented response|Verification|
|---|---|---|---|
|LOG-010|Certificate transmission skipped during supplier portal upload.|Hold the batch; request the traceable material certificate and require document validation before goods receipt release.|Quality verified the certificate against the lot identifier.|

The verification column describes the fictional historical event, not approval of a new shipment. A retrieval method cannot authorize execution.

### Strategy analysis — Q11: What controls address temperature excursions and reefer power interruption during handoff?

**Labeled sources:** LOG-002, LOG-011. **Required action(s):** Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff. Reconnect approved shore power; quarantine if logger exceeds specification and assign a signed power handover checklist.

**vector** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-011, LOG-002, LOG-019`. Missing: none; extra: LOG-019.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-011 — Reefer power disconnected during dwell|0.32153|labeled|
|2|LOG-002 — Chilled shipment temperature excursion|0.18687|labeled|
|3|LOG-019 — Packaging humidity during cold-chain transfer|0.06516|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**keyword** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-011, LOG-002, LOG-019`. Missing: none; extra: LOG-019.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-011 — Reefer power disconnected during dwell|0.50000|labeled|
|2|LOG-002 — Chilled shipment temperature excursion|0.40000|labeled|
|3|LOG-019 — Packaging humidity during cold-chain transfer|0.20000|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**tree** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-011, LOG-002, LOG-019`. Missing: none; extra: LOG-019.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-011 — Reefer power disconnected during dwell|0.32153|labeled|
|2|LOG-002 — Chilled shipment temperature excursion|0.18687|labeled|
|3|LOG-019 — Packaging humidity during cold-chain transfer|0.06516|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**hybrid** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-011, LOG-002, LOG-019`. Missing: none; extra: LOG-019.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-011 — Reefer power disconnected during dwell|0.03279|labeled|
|2|LOG-002 — Chilled shipment temperature excursion|0.03226|labeled|
|3|LOG-019 — Packaging humidity during cold-chain transfer|0.03175|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**latent** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-011, LOG-002, LOG-019`. Missing: none; extra: LOG-019.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-011 — Reefer power disconnected during dwell|0.96232|labeled|
|2|LOG-002 — Chilled shipment temperature excursion|0.88297|labeled|
|3|LOG-019 — Packaging humidity during cold-chain transfer|0.52325|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**summary** — precision 0.100, recall 1.000, first relevant reciprocal rank 0.500. Returned `LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020`. Missing: none; extra: LOG-001, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020.

**Evidence check:**

|Source|Observed cause|Documented response|Verification|
|---|---|---|---|
|LOG-002|Unpowered transfer and open door during cross-dock handling.|Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.|Quality disposition was recorded and subsequent logger trace remained within the shipment specification.|
|LOG-011|No ownership assigned to power connection during shift change.|Reconnect approved shore power; quarantine if logger exceeds specification and assign a signed power handover checklist.|Power and logger records were reviewed by quality.|

The verification column describes the fictional historical event, not approval of a new shipment. A retrieval method cannot authorize execution.

### Strategy analysis — Q12: What documentation is needed when tariff classification and packing list are both incorrect?

**Labeled sources:** LOG-005, LOG-012. **Required action(s):** Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission. Generate a complete packing list; validate carton counts and weights with shipping records before broker submission.

**vector** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-005, LOG-012`. Missing: none; extra: none.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-005 — Customs hold for classification mismatch|0.27067|labeled|
|2|LOG-012 — Missing packing list delays clearance|0.18196|labeled|

**keyword** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-005, LOG-012, LOG-001`. Missing: none; extra: LOG-001.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-005 — Customs hold for classification mismatch|0.44444|labeled|
|2|LOG-012 — Missing packing list delays clearance|0.33333|labeled|
|3|LOG-001 — Ocean freight rollover at origin|0.11111|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**tree** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-005, LOG-012`. Missing: none; extra: none.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-005 — Customs hold for classification mismatch|0.27067|labeled|
|2|LOG-012 — Missing packing list delays clearance|0.18196|labeled|

**hybrid** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-005, LOG-012, LOG-003`. Missing: none; extra: LOG-003.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-005 — Customs hold for classification mismatch|0.03279|labeled|
|2|LOG-012 — Missing packing list delays clearance|0.03226|labeled|
|3|LOG-003 — Inventory count mismatch on aisle B|0.03150|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**latent** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-005, LOG-012, LOG-017`. Missing: none; extra: LOG-017.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-005 — Customs hold for classification mismatch|0.94955|labeled|
|2|LOG-012 — Missing packing list delays clearance|0.89070|labeled|
|3|LOG-017 — Export invoice currency discrepancy|0.60516|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**summary** — precision 0.100, recall 1.000, first relevant reciprocal rank 0.200. Returned `LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020`. Missing: none; extra: LOG-001, LOG-002, LOG-003, LOG-004, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020.

**Evidence check:**

|Source|Observed cause|Documented response|Verification|
|---|---|---|---|
|LOG-005|Tariff code mismatch between invoice and customs entry.|Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission.|Broker recorded corrected entry and customs release notice.|
|LOG-012|Incomplete packing list export from the ERP.|Generate a complete packing list; validate carton counts and weights with shipping records before broker submission.|Broker acknowledged the corrected document package.|

The verification column describes the fictional historical event, not approval of a new shipment. A retrieval method cannot authorize execution.

### Strategy analysis — Q13: How can we manage low stock from lead-time increases and forecast bias?

**Labeled sources:** LOG-007, LOG-013. **Required action(s):** Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval. Review lead-time variability; update approved reorder point and safety stock; raise replenishment exception.

**vector** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-013, LOG-007`. Missing: none; extra: none.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-013 — Safety stock below reorder threshold|0.31925|labeled|
|2|LOG-007 — Forecast bias creates excess stock|0.29343|labeled|

**keyword** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-013, LOG-007, LOG-003`. Missing: none; extra: LOG-003.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-013 — Safety stock below reorder threshold|0.50000|labeled|
|2|LOG-007 — Forecast bias creates excess stock|0.40000|labeled|
|3|LOG-003 — Inventory count mismatch on aisle B|0.10000|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**tree** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-013, LOG-007`. Missing: none; extra: none.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-013 — Safety stock below reorder threshold|0.31925|labeled|
|2|LOG-007 — Forecast bias creates excess stock|0.29343|labeled|

**hybrid** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-013, LOG-007, LOG-003`. Missing: none; extra: LOG-003.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-013 — Safety stock below reorder threshold|0.03279|labeled|
|2|LOG-007 — Forecast bias creates excess stock|0.03226|labeled|
|3|LOG-003 — Inventory count mismatch on aisle B|0.03175|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**latent** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-013, LOG-007, LOG-017`. Missing: none; extra: LOG-017.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-013 — Safety stock below reorder threshold|0.87445|labeled|
|2|LOG-007 — Forecast bias creates excess stock|0.82681|labeled|
|3|LOG-017 — Export invoice currency discrepancy|0.23303|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**summary** — precision 0.100, recall 1.000, first relevant reciprocal rank 0.143. Returned `LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020`. Missing: none; extra: LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020.

**Evidence check:**

|Source|Observed cause|Documented response|Verification|
|---|---|---|---|
|LOG-007|Promotional uplift was retained after the event ended.|Remove stale promotion assumptions; monitor forecast bias and adjust replenishment parameters through planning approval.|Next planning cycle removed the obsolete uplift and recorded bias review.|
|LOG-013|Reorder settings had not been updated after lead-time changes.|Review lead-time variability; update approved reorder point and safety stock; raise replenishment exception.|Planner signed the parameter change and confirmed open supply.|

The verification column describes the fictional historical event, not approval of a new shipment. A retrieval method cannot authorize execution.

### Strategy analysis — Q14: How do we improve supplier delivery recovery and OTIF reporting?

**Labeled sources:** LOG-004, LOG-016. **Required action(s):** Agree a capacity recovery plan; qualify an alternate supplier and review on-time-in-full performance weekly. Define OTIF against committed receipt date and full ordered quantity; reconcile the scorecard to receiving events.

**vector** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-016, LOG-020, LOG-004`. Missing: none; extra: LOG-020.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-016 — Supplier OTIF reporting inconsistency|0.23768|labeled|
|2|LOG-020 — Last-mile delivery proof not uploaded|0.16294|not labeled|
|3|LOG-004 — Supplier delivery misses due to capacity|0.16140|labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**keyword** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-016, LOG-004, LOG-020`. Missing: none; extra: LOG-020.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-016 — Supplier OTIF reporting inconsistency|0.71429|labeled|
|2|LOG-004 — Supplier delivery misses due to capacity|0.57143|labeled|
|3|LOG-020 — Last-mile delivery proof not uploaded|0.42857|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**tree** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-016, LOG-020, LOG-004`. Missing: none; extra: LOG-020.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-016 — Supplier OTIF reporting inconsistency|0.23768|labeled|
|2|LOG-020 — Last-mile delivery proof not uploaded|0.16294|not labeled|
|3|LOG-004 — Supplier delivery misses due to capacity|0.16140|labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**hybrid** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-016, LOG-004, LOG-020`. Missing: none; extra: LOG-020.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-016 — Supplier OTIF reporting inconsistency|0.03279|labeled|
|2|LOG-004 — Supplier delivery misses due to capacity|0.03200|labeled|
|3|LOG-020 — Last-mile delivery proof not uploaded|0.03200|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**latent** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-016, LOG-020, LOG-004`. Missing: none; extra: LOG-020.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-016 — Supplier OTIF reporting inconsistency|0.86042|labeled|
|2|LOG-020 — Last-mile delivery proof not uploaded|0.76343|not labeled|
|3|LOG-004 — Supplier delivery misses due to capacity|0.55121|labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**summary** — precision 0.100, recall 1.000, first relevant reciprocal rank 0.250. Returned `LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020`. Missing: none; extra: LOG-001, LOG-002, LOG-003, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-017, LOG-018, LOG-019, LOG-020.

**Evidence check:**

|Source|Observed cause|Documented response|Verification|
|---|---|---|---|
|LOG-004|Single press failure and no alternate approved capacity.|Agree a capacity recovery plan; qualify an alternate supplier and review on-time-in-full performance weekly.|Supplier confirmed a dated recovery schedule and alternative sourcing entered qualification.|
|LOG-016|Incorrect metric definition and partial-delivery treatment.|Define OTIF against committed receipt date and full ordered quantity; reconcile the scorecard to receiving events.|Audited sample matched purchase order and receipt quantities.|

The verification column describes the fictional historical event, not approval of a new shipment. A retrieval method cannot authorize execution.

### Strategy analysis — Q15: How should a hub handle late trucks and overlapping dock appointments?

**Labeled sources:** LOG-008, LOG-015. **Required action(s):** Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips. Cap appointments by available dock doors; stagger arrival windows and reserve urgent capacity.

**vector** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-008, LOG-015`. Missing: none; extra: none.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-008 — Late truck arrival at distribution hub|0.18660|labeled|
|2|LOG-015 — Dock congestion due to appointment overlap|0.11703|labeled|

**keyword** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-008, LOG-015, LOG-001`. Missing: none; extra: LOG-001.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-008 — Late truck arrival at distribution hub|0.57143|labeled|
|2|LOG-015 — Dock congestion due to appointment overlap|0.42857|labeled|
|3|LOG-001 — Ocean freight rollover at origin|0.28571|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**tree** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-008, LOG-015`. Missing: none; extra: none.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-008 — Late truck arrival at distribution hub|0.18660|labeled|
|2|LOG-015 — Dock congestion due to appointment overlap|0.11703|labeled|

**hybrid** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-008, LOG-015, LOG-001`. Missing: none; extra: LOG-001.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-008 — Late truck arrival at distribution hub|0.03279|labeled|
|2|LOG-015 — Dock congestion due to appointment overlap|0.03226|labeled|
|3|LOG-001 — Ocean freight rollover at origin|0.03175|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**latent** — precision 0.667, recall 1.000, first relevant reciprocal rank 1.000. Returned `LOG-008, LOG-015, LOG-001`. Missing: none; extra: LOG-001.

|Rank|Record and title|Score|Relevance|
|---|---|---|---|
|1|LOG-008 — Late truck arrival at distribution hub|0.94390|labeled|
|2|LOG-015 — Dock congestion due to appointment overlap|0.78141|labeled|
|3|LOG-001 — Ocean freight rollover at origin|0.23391|not labeled|
 Every labeled record is present; the remaining slots are potential distractors. Rerank or shrink k only if multi-source recall remains intact.

**summary** — precision 0.100, recall 1.000, first relevant reciprocal rank 0.125. Returned `LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-008, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-015, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020`. Missing: none; extra: LOG-001, LOG-002, LOG-003, LOG-004, LOG-005, LOG-006, LOG-007, LOG-009, LOG-010, LOG-011, LOG-012, LOG-013, LOG-014, LOG-016, LOG-017, LOG-018, LOG-019, LOG-020.

**Evidence check:**

|Source|Observed cause|Documented response|Verification|
|---|---|---|---|
|LOG-008|Inaccurate travel-time estimate and missing milestone alert.|Add route-specific transit buffer; require GPS milestone updates and rebook dock appointments when ETA slips.|Appointment and actual arrival timestamps were reconciled.|
|LOG-015|Appointment scheduler allowed overbooking of dock capacity.|Cap appointments by available dock doors; stagger arrival windows and reserve urgent capacity.|The next appointment plan matched door capacity.|

The verification column describes the fictional historical event, not approval of a new shipment. A retrieval method cannot authorize execution.

