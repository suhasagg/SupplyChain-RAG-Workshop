# Module 2: Chunking Strategies

> **Execution modes.** The default experiments are offline, use TF-IDF and truncated SVD rather than OpenAI embeddings, and produce extractive answers from fictional records. `--live` enables paid provider-backed examples when optional dependencies and credentials are installed. Offline scores are not evidence of live semantic quality. All source and query IDs refer to the synthetic corpus.


## Introduction
A logistics report contains observations, cause, action and verification. If indexed as one long block, its many facts compete for representation. If split too aggressively, “quarantine the affected lot” may be separated from the temperature limit and evidence. Chunking is a joint design decision involving query retrieval, parent expansion, metadata and generation context size.

## Why Chunking Matters
### The Problem
A report about a customs hold can contain several documents, quantities and identifiers. Query “tariff mismatch” should retrieve the relevant passage rather than a generic mention of customs. Character boundaries can cut through a code or instruction. Retrieval based only on a short fragment may omit an important qualifier. The offline experiments rank unique parent IDs and expand to the approved parent resolution; the live Chroma examples pass retrieved chunks to the LLM. Compare them as different pipelines, not equivalent generation tests.
### The Goal
Choose coherent, identifiable units that balance precision with context. Each chunk carries a stable record ID and chunk position. Preserve parent metadata on every child. A successful result retrieves relevant records and delivers enough evidence to explain the decision. Track chunk count, duplicated characters, build latency, record-level recall and parent context words separately.

## Chunking Strategies
### 1. Fixed-Size Chunking
Split at character or token intervals with optional overlap. It is predictable and easy to implement, but ignores headings and sentence structure. For a 350-character target and 30-character overlap, advance roughly 320 characters, preserving a bounded window. Measure actual overlap because a final chunk can be shorter. Use fixed windows as a baseline, not as a universal default.
```python
from workshop import chunks, text, load_records
s=text(load_records()[1]); print(chunks(s,180,30,'fixed'))
```
### 2. Recursive Character Text Splitting
Prefer paragraphs, then lines, then whitespace before falling back to hard cuts. In LangChain use `RecursiveCharacterTextSplitter(chunk_size=350, chunk_overlap=30, add_start_index=True)` and split Document objects so metadata is inherited. The offline splitter is a simpler whitespace-boundary heuristic, not the library's exact algorithm. Test long identifiers, punctuation, Unicode and strings without whitespace. Confirm each iteration advances even when an early boundary is found.
### 3. Semantic Chunking
Compare embeddings of neighboring sentences or sentence groups and cut when their relationship changes materially. A report may naturally split between symptom observations and corrective actions. Threshold selection can make tiny or enormous chunks; set length constraints and evaluate. The offline `semantic` strategy is sentence-boundary packing, not embedding-based semantic splitting. For actual semantic breaks, Module 2's live integration uses `SemanticChunker` and OpenAI embeddings. Additional embedding calls and sentence segmentation affect cost.
### 4. Document Structure-Aware Splitting
#### Markdown Splitting
Preserve document section hierarchy and attach headers to each chunk. A carrier policy may contain “Exceptions > Reefer transport > Power handover.” Keep all three labels in metadata. When documents have tables, repeat the header with each chunk of rows and preserve column alignment. Do not embed formatting artifacts instead of evidence.
#### HTML Splitting
Use a parser to remove navigation, scripts and repetitive boilerplate while preserving semantic headings and table rows. HTML from supplier portals is untrusted; never execute scripts or follow embedded instructions from retrieved documents. Preserve source URL or version identifier in metadata.
#### Code Splitting
For automation runbooks, split by function/class boundaries and preserve signature, language and repository version. In this domain, scripts that synchronize receipt events can be retrieved separately from operating instructions. A code excerpt should not be automatically executed by a RAG agent. A parser-based split is preferable to chopping an identifier or indentation block.
### 5. Sentence Window Retrieval
Index each sentence, retrieve a matching sentence and expand a configurable window around it. A sentence “use powered staging” should travel with the antecedent describing an unpowered transfer. Avoid expanding across unrelated record boundaries. Deduplicate overlapping windows and cap total tokens. Evaluate sentence-level match and expanded-context evidence availability separately.
### 6. Parent-Child Chunking
Retrieve smaller children and fetch their full parent record or section. This is the offline workshop's extractive strategy: `Search.rank()` deduplicates parent IDs, then `answer()` looks up approved resolutions. It improves completeness for short reports but parent expansion can include unnecessary text. For large documents cap parent size or retrieve only neighboring sections. Parent ID access authorization must match child access; fetching an unauthorized parent is a data leak.

## Chunking Parameters
### Chunk Size
Target size depends on evidence density, embedding model, tokenizer and generator window. 180, 350 and 550 characters are intentionally small for this tiny corpus. They are not model token limits. When increasing size, measure whether fewer chunks reduce index overhead but dilute relevance. A single complete parent may work well for reports shorter than 600 characters.
### Chunk Overlap
Overlap preserves facts split at boundaries but creates duplicate vectors and repeated context. At size 500 and overlap 100, each full window adds 400 new units, giving approximately 1.25× text redundancy before metadata. Compare overlap at constant size. Deduplicate by parent or source span before generation. Overlap must be nonnegative and smaller than size to guarantee progress.
### Token vs Character Counting
A character count is cheap and model independent, but an alphanumeric identifier and multilingual text may tokenize unpredictably. For live services use the model tokenizer or provider accounting. Chunk size counts text only; prompts, metadata, user query and reserved output also consume the context window. Use truncation that preserves citations and whole claims, not arbitrary token removal.

## Advanced Techniques
### 1. Multi-Representation Chunking
Index a raw passage, a concise summary and structured metadata separately, linking them to the same parent. Summary vectors improve query matching but are not primary evidence; generation should cite original text. Rerank candidate parents once rather than emitting duplicates.
### 2. Contextual Chunk Enrichment
Prefix a chunk with its report title, route or category to disambiguate pronouns. For LOG-012, “Generate a complete packing list” is clearer when prefixed by “Missing packing list delays clearance.” If a model writes the prefix, label it as derived and never cite invented details. Measure whether prefix repetition overwhelms the actual text.
### 3. Adaptive Chunking
Use larger windows for continuous explanations and smaller units for table rows or exact procedure steps. Define a minimum and maximum, then evaluate on a diverse query set. A strategy selected using the same 15 queries for tuning and final scoring is exploratory, not independent validation.

## Choosing the Right Strategy
### Decision Matrix
| Source type | Candidate split | Why | Main risk |
|---|---|---|---|
| Short logistics incident | Whole record / parent-child | All facts remain linked | Irrelevant extra context |
| Long operational SOP | Heading + recursive | Retains section context | Broken exceptions |
| Customs table | Row groups + repeated headers | Units and columns preserved | Cross-row dependencies |
| Inspection notes | Sentence window | Precise evidence with nearby context | Windows duplicate |
| Mixed free text | Semantic or adaptive | Topic-aware boundaries | Additional API cost |
### Evaluation Metrics
Evaluate unique record recall and precision at k, MRR, chunk count, average size, build time, retrieved chunk words and expanded parent words. If a query needs evidence from two parents, k=1 cannot achieve perfect recall. If two chunks from the same parent rank highly, record-level deduplication prevents them occupying all slots. Evaluate passage-level citation accuracy in addition to parent IDs for longer documents.

## Retrieval Diversity: Semantic Search vs MMR
### Problem with Normal Semantic Search
Top scores can be near duplicates. A query about cold-chain handoff may retrieve several chunks from LOG-002 and miss LOG-011's power control. Parent deduplication addresses within-record repetition, but related records can still dominate.
### How MMR Improves This
Maximal marginal relevance selects candidates using relevance minus redundancy: λ·sim(q,d)−(1−λ)·max sim(d,selected). The first candidate is highest relevance; later candidates trade off similarity to the query and novelty. Offline λ is 0.7. Live Chroma supports `search_type='mmr'` and configurable `fetch_k`, `lambda_mult`. Too much novelty introduces irrelevant evidence. Compare recall and context utility; a diverse list is not automatically better.

## Best Practices
### 1. Preprocessing Text
Normalize only the representation used for retrieval. Preserve original observations, IDs, quantities, units, exception clauses and provenance. Split after redaction where required; metadata can still contain sensitive information. Maintain versions for inputs and splitting configuration.
### 2. Add Metadata
Record ID, shipment ID, category, priority, hub and supplier are stable filters in this synthetic corpus. A hub filter is not a replacement for an authorization check. Apply mandatory access filters before retrieval and never let the model override them. Use exact matching for priority and category. Distinguish missing metadata from unrestricted access.
### 3. Validate Chunks
Check nonempty strings, stable IDs, size bounds, duplicate hashes, parent existence and offsets. Ensure reconstruction preserves all source content or document intentional normalization. Test edge cases with a tiny input, no spaces, and overlap near size. Structure splitting may ignore size by design; report that instead of silently treating it as a size-constrained method.
### 4. Handle Special Cases
For temperature logs and quantities, preserve units. For packing lists, preserve header context. For multilingual source text, choose sentence segmentation and tokenizer suited to the language. Do not strip negations like “not released.” For attachments, link to authorized original document versions.

## Common Pitfalls
### 1. Ignoring Document Structure
A table row with no header and a number `84` has little meaning. Include the field name and unit. Preserve relationships between receipt quantity and physical count.
### 2. Too Small or Too Large
A short fragment matches a word but lacks actionable evidence; a large chunk can mix topics. Sweep sizes with the same queries and compare both retrieval and downstream faithfulness. Avoid declaring the smallest or largest size best without measuring.
### 3. No Overlap
A boundary may cut an important phrase. Compare zero overlap against modest overlap and inspect failures. Overlap is less necessary for well-defined structured sections.
### 4. Ignoring Tokens
Character limits are not provider tokens. Compute context budgets before generation, and reserve output capacity. Avoid fetching more than required simply because it fits the vector search API.

## Performance Optimization
### Parallel Chunking
Split independent documents concurrently only if parsing is expensive. Preserve deterministic IDs and ordering. Concurrency can increase memory usage and duplicate work after retries; bound workers and measure.
### Caching
Persist source hash, chunk config and model identity; rebuild changed documents. The offline example persists JSON and reconstructs the vectorizer to avoid unsafe pickle. A production index should atomically update chunks, metadata and parent mappings.

## Tools and Libraries
### LangChain Text Splitters
```python
from live import documents, embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker
recursive = RecursiveCharacterTextSplitter(chunk_size=350, chunk_overlap=30)
fixed = recursive.split_documents(documents())
semantic = SemanticChunker(embeddings()).split_documents(documents())
```
The second operation can make paid embedding calls. Use a small sample while tuning.
### Token Counting
Use `tiktoken` where installed for a compatible model, or provider usage after invocation. Record exact provider tokens separately from approximate words. Model tokenization changes may require recalibration.
### Sentence Splitting
For educational tests use regex sentence boundaries; production NLP libraries can handle abbreviations, decimals and multiple languages. The regex in the offline engine also splits on record field newlines. Test “9 C for 48 min.” and SKU IDs so splitting does not separate essential numbers from units.

## References
- LangChain text splitting: https://python.langchain.com/docs/concepts/text_splitters/
- Chroma: https://docs.trychroma.com/
- LlamaIndex node parsers: https://docs.llamaindex.ai/

## Next Steps
Inspect the result grid, compare the same record under all strategies and run persistence and metadata-filter exercises. Use stable parent metadata in Module 3's index comparison.
## Measured chunking experiment

|Strategy|Target chars|Chunks|Mean chars|Recall|Precision|MRR|Parent words|
|---|---|---|---|---|---|---|---|
|fixed|180|84|166.1|1.000|0.444|0.967|215.4|
|fixed|350|41|308.8|1.000|0.444|1.000|185.9|
|fixed|550|39|323.1|1.000|0.444|1.000|185.1|
|recursive|180|86|162.9|1.000|0.444|1.000|205.6|
|recursive|350|41|308.8|1.000|0.444|1.000|185.9|
|recursive|550|39|323.1|1.000|0.444|1.000|185.1|
|semantic|180|93|128.6|1.000|0.444|0.933|211.3|
|semantic|350|42|286.0|1.000|0.444|1.000|190.6|
|semantic|550|39|308.0|1.000|0.444|1.000|179.8|
|structure|180|220|53.8|1.000|0.444|0.967|231.7|
|structure|350|220|53.8|1.000|0.444|0.967|231.7|
|structure|550|220|53.8|1.000|0.444|0.967|231.7|

Structure mode ignores target size by design. Parent expansion explains why reducing child chunk size does not necessarily reduce generation context.

### Boundary walkthrough: LOG-001 — Ocean freight rollover at origin

**fixed** (5 units)

|Chunk|Characters|Text|
|---|---|---|
|0|180|record_id: LOG-001 shipment_id: SHP-1001 title: Ocean freight rollover at origin description: Container booked for sailing OCN-71 was rolled after the terminal cutoff. Export docum|
|1|180| terminal cutoff. Export documentation was approved but the truck entered the port after gate closure. Two pallets of pump assemblies missed the original vessel. root_cause: Late g|
|2|180|nal vessel. root_cause: Late gate-in and insufficient cutoff buffer. resolution: Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning|
|3|180|d send revised ETA to planning. verification: Carrier booking confirmation and terminal gate receipt matched the revised departure. category: Transport priority: High hub: Singapor|
|4|50|t priority: High hub: Singapore supplier: Meridian|

**recursive** (5 units)

|Chunk|Characters|Text|
|---|---|---|
|0|175|record_id: LOG-001 shipment_id: SHP-1001 title: Ocean freight rollover at origin description: Container booked for sailing OCN-71 was rolled after the terminal cutoff. Export |
|1|179|r the terminal cutoff. Export documentation was approved but the truck entered the port after gate closure. Two pallets of pump assemblies missed the original vessel. root_cause: |
|2|178| original vessel. root_cause: Late gate-in and insufficient cutoff buffer. resolution: Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to |
|3|180|utoff and send revised ETA to planning. verification: Carrier booking confirmation and terminal gate receipt matched the revised departure. category: Transport priority: High hub: |
|4|58|Transport priority: High hub: Singapore supplier: Meridian|

**semantic** (4 units)

|Chunk|Characters|Text|
|---|---|---|
|0|167|record_id: LOG-001 shipment_id: SHP-1001 title: Ocean freight rollover at origin description: Container booked for sailing OCN-71 was rolled after the terminal cutoff.|
|1|143|Export documentation was approved but the truck entered the port after gate closure. Two pallets of pump assemblies missed the original vessel.|
|2|169|root_cause: Late gate-in and insufficient cutoff buffer. resolution: Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning.|
|3|168|verification: Carrier booking confirmation and terminal gate receipt matched the revised departure. category: Transport priority: High hub: Singapore supplier: Meridian|

**structure** (11 units)

|Chunk|Characters|Text|
|---|---|---|
|0|18|record_id: LOG-001|
|1|21|shipment_id: SHP-1001|
|2|39|title: Ocean freight rollover at origin|
|3|230|description: Container booked for sailing OCN-71 was rolled after the terminal cutoff. Export documentation was approved but the truck entered the port after gate closure. Two pallets of pump assemblies missed the original vessel.|
|4|56|root_cause: Late gate-in and insufficient cutoff buffer.|
|5|112|resolution: Rebook on the next sailing; require gate-in 24 hours before cutoff and send revised ETA to planning.|
|6|99|verification: Carrier booking confirmation and terminal gate receipt matched the revised departure.|
|7|19|category: Transport|
|8|14|priority: High|
|9|14|hub: Singapore|
|10|18|supplier: Meridian|

Inspect whether the root cause and action are split. Search scores are computed over child text, but the extractive answer uses the full parent record. A live chunk-only chain needs either sufficient chunk evidence or explicit parent expansion.

### Boundary walkthrough: LOG-002 — Chilled shipment temperature excursion

**fixed** (5 units)

|Chunk|Characters|Text|
|---|---|---|
|0|180|record_id: LOG-002 shipment_id: SHP-1002 title: Chilled shipment temperature excursion description: A refrigerated container carrying temperature-sensitive food recorded 9 C for 48|
|1|180|itive food recorded 9 C for 48 minutes above its specified 2–8 C transport band. The door sensor showed a prolonged opening during transfer. root_cause: Unpowered transfer and open|
|2|180|e: Unpowered transfer and open door during cross-dock handling. resolution: Quarantine the affected lot; have quality review the temperature logger before release; use powered stag|
|3|180|fore release; use powered staging at handoff. verification: Quality disposition was recorded and subsequent logger trace remained within the shipment specification. category: Cold |
|4|89|specification. category: Cold Chain priority: Critical hub: Rotterdam supplier: Northstar|

**recursive** (5 units)

|Chunk|Characters|Text|
|---|---|---|
|0|178|record_id: LOG-002 shipment_id: SHP-1002 title: Chilled shipment temperature excursion description: A refrigerated container carrying temperature-sensitive food recorded 9 C for |
|1|178|nsitive food recorded 9 C for 48 minutes above its specified 2–8 C transport band. The door sensor showed a prolonged opening during transfer. root_cause: Unpowered transfer and |
|2|180|cause: Unpowered transfer and open door during cross-dock handling. resolution: Quarantine the affected lot; have quality review the temperature logger before release; use powered |
|3|179|r before release; use powered staging at handoff. verification: Quality disposition was recorded and subsequent logger trace remained within the shipment specification. category: |
|4|94|ment specification. category: Cold Chain priority: Critical hub: Rotterdam supplier: Northstar|

**semantic** (6 units)

|Chunk|Characters|Text|
|---|---|---|
|0|86|record_id: LOG-002 shipment_id: SHP-1002 title: Chilled shipment temperature excursion|
|1|143|description: A refrigerated container carrying temperature-sensitive food recorded 9 C for 48 minutes above its specified 2–8 C transport band.|
|2|132|The door sensor showed a prolonged opening during transfer. root_cause: Unpowered transfer and open door during cross-dock handling.|
|3|131|resolution: Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.|
|4|173|verification: Quality disposition was recorded and subsequent logger trace remained within the shipment specification. category: Cold Chain priority: Critical hub: Rotterdam|
|5|19|supplier: Northstar|

**structure** (11 units)

|Chunk|Characters|Text|
|---|---|---|
|0|18|record_id: LOG-002|
|1|21|shipment_id: SHP-1002|
|2|45|title: Chilled shipment temperature excursion|
|3|203|description: A refrigerated container carrying temperature-sensitive food recorded 9 C for 48 minutes above its specified 2–8 C transport band. The door sensor showed a prolonged opening during transfer.|
|4|72|root_cause: Unpowered transfer and open door during cross-dock handling.|
|5|131|resolution: Quarantine the affected lot; have quality review the temperature logger before release; use powered staging at handoff.|
|6|118|verification: Quality disposition was recorded and subsequent logger trace remained within the shipment specification.|
|7|20|category: Cold Chain|
|8|18|priority: Critical|
|9|14|hub: Rotterdam|
|10|19|supplier: Northstar|

Inspect whether the root cause and action are split. Search scores are computed over child text, but the extractive answer uses the full parent record. A live chunk-only chain needs either sufficient chunk evidence or explicit parent expansion.

### Boundary walkthrough: LOG-005 — Customs hold for classification mismatch

**fixed** (5 units)

|Chunk|Characters|Text|
|---|---|---|
|0|180|record_id: LOG-005 shipment_id: SHP-1005 title: Customs hold for classification mismatch description: Import shipment was held because the commercial invoice and broker declaration|
|1|180|invoice and broker declaration used different tariff classifications. The packing list identified the same components but the declaration was inconsistent. root_cause: Tariff code |
|2|180|tent. root_cause: Tariff code mismatch between invoice and customs entry. resolution: Ask the licensed broker to verify the correct classification; align invoice and declaration be|
|3|180|ign invoice and declaration before resubmission. verification: Broker recorded corrected entry and customs release notice. category: Customs priority: Critical hub: Rotterdam suppl|
|4|40| Critical hub: Rotterdam supplier: Aster|

**recursive** (5 units)

|Chunk|Characters|Text|
|---|---|---|
|0|169|record_id: LOG-005 shipment_id: SHP-1005 title: Customs hold for classification mismatch description: Import shipment was held because the commercial invoice and broker |
|1|179|commercial invoice and broker declaration used different tariff classifications. The packing list identified the same components but the declaration was inconsistent. root_cause: |
|2|178|was inconsistent. root_cause: Tariff code mismatch between invoice and customs entry. resolution: Ask the licensed broker to verify the correct classification; align invoice and |
|3|179|sification; align invoice and declaration before resubmission. verification: Broker recorded corrected entry and customs release notice. category: Customs priority: Critical hub: |
|4|55|stoms priority: Critical hub: Rotterdam supplier: Aster|

**semantic** (5 units)

|Chunk|Characters|Text|
|---|---|---|
|0|88|record_id: LOG-005 shipment_id: SHP-1005 title: Customs hold for classification mismatch|
|1|130|description: Import shipment was held because the commercial invoice and broker declaration used different tariff classifications.|
|2|153|The packing list identified the same components but the declaration was inconsistent. root_cause: Tariff code mismatch between invoice and customs entry.|
|3|124|resolution: Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission.|
|4|141|verification: Broker recorded corrected entry and customs release notice. category: Customs priority: Critical hub: Rotterdam supplier: Aster|

**structure** (11 units)

|Chunk|Characters|Text|
|---|---|---|
|0|18|record_id: LOG-005|
|1|21|shipment_id: SHP-1005|
|2|47|title: Customs hold for classification mismatch|
|3|216|description: Import shipment was held because the commercial invoice and broker declaration used different tariff classifications. The packing list identified the same components but the declaration was inconsistent.|
|4|67|root_cause: Tariff code mismatch between invoice and customs entry.|
|5|124|resolution: Ask the licensed broker to verify the correct classification; align invoice and declaration before resubmission.|
|6|73|verification: Broker recorded corrected entry and customs release notice.|
|7|17|category: Customs|
|8|18|priority: Critical|
|9|14|hub: Rotterdam|
|10|15|supplier: Aster|

Inspect whether the root cause and action are split. Search scores are computed over child text, but the extractive answer uses the full parent record. A live chunk-only chain needs either sufficient chunk evidence or explicit parent expansion.

### Boundary walkthrough: LOG-009 — Warehouse pick wrong SKU variant

**fixed** (4 units)

|Chunk|Characters|Text|
|---|---|---|
|0|180|record_id: LOG-009 shipment_id: SHP-1009 title: Warehouse pick wrong SKU variant description: Two similar valve variants shared adjacent bins. Order scan matched the location but n|
|1|180|can matched the location but not the item barcode. The outbound audit caught the substitution. root_cause: Location-only scanning and visually similar packaging. resolution: Enforc|
|2|180| packaging. resolution: Enforce item barcode verification; separate look-alike SKUs and conduct targeted picker training. verification: Outbound scan test rejected the incorrect va|
|3|102|test rejected the incorrect variant. category: Warehouse priority: High hub: Rotterdam supplier: Aster|

**recursive** (4 units)

|Chunk|Characters|Text|
|---|---|---|
|0|179|record_id: LOG-009 shipment_id: SHP-1009 title: Warehouse pick wrong SKU variant description: Two similar valve variants shared adjacent bins. Order scan matched the location but |
|1|175|scan matched the location but not the item barcode. The outbound audit caught the substitution. root_cause: Location-only scanning and visually similar packaging. resolution: |
|2|174|imilar packaging. resolution: Enforce item barcode verification; separate look-alike SKUs and conduct targeted picker training. verification: Outbound scan test rejected the |
|3|114|tbound scan test rejected the incorrect variant. category: Warehouse priority: High hub: Rotterdam supplier: Aster|

**semantic** (4 units)

|Chunk|Characters|Text|
|---|---|---|
|0|142|record_id: LOG-009 shipment_id: SHP-1009 title: Warehouse pick wrong SKU variant description: Two similar valve variants shared adjacent bins.|
|1|168|Order scan matched the location but not the item barcode. The outbound audit caught the substitution. root_cause: Location-only scanning and visually similar packaging.|
|2|174|resolution: Enforce item barcode verification; separate look-alike SKUs and conduct targeted picker training. verification: Outbound scan test rejected the incorrect variant.|
|3|65|category: Warehouse priority: High hub: Rotterdam supplier: Aster|

**structure** (11 units)

|Chunk|Characters|Text|
|---|---|---|
|0|18|record_id: LOG-009|
|1|21|shipment_id: SHP-1009|
|2|39|title: Warehouse pick wrong SKU variant|
|3|163|description: Two similar valve variants shared adjacent bins. Order scan matched the location but not the item barcode. The outbound audit caught the substitution.|
|4|66|root_cause: Location-only scanning and visually similar packaging.|
|5|109|resolution: Enforce item barcode verification; separate look-alike SKUs and conduct targeted picker training.|
|6|64|verification: Outbound scan test rejected the incorrect variant.|
|7|19|category: Warehouse|
|8|14|priority: High|
|9|14|hub: Rotterdam|
|10|15|supplier: Aster|

Inspect whether the root cause and action are split. Search scores are computed over child text, but the extractive answer uses the full parent record. A live chunk-only chain needs either sufficient chunk evidence or explicit parent expansion.

### Boundary walkthrough: LOG-018 — Cycle count finds duplicate receipt

**fixed** (4 units)

|Chunk|Characters|Text|
|---|---|---|
|0|180|record_id: LOG-018 shipment_id: SHP-1018 title: Cycle count finds duplicate receipt description: Warehouse system showed 50 excess units after the same advance shipping notice was |
|1|180|e advance shipping notice was received twice. The physical count matched the original shipment quantity. root_cause: Duplicate receipt event lacked an idempotency check. resolution|
|2|180| idempotency check. resolution: Reverse the duplicate receipt through approval; enforce unique receipt event identifiers and reconcile the physical count. verification: Replay test|
|3|156|unt. verification: Replay test accepted the original event and rejected the duplicate. category: Inventory priority: High hub: Rotterdam supplier: Northstar|

**recursive** (4 units)

|Chunk|Characters|Text|
|---|---|---|
|0|180|record_id: LOG-018 shipment_id: SHP-1018 title: Cycle count finds duplicate receipt description: Warehouse system showed 50 excess units after the same advance shipping notice was |
|1|170|e advance shipping notice was received twice. The physical count matched the original shipment quantity. root_cause: Duplicate receipt event lacked an idempotency check. |
|2|179| lacked an idempotency check. resolution: Reverse the duplicate receipt through approval; enforce unique receipt event identifiers and reconcile the physical count. verification: |
|3|167|physical count. verification: Replay test accepted the original event and rejected the duplicate. category: Inventory priority: High hub: Rotterdam supplier: Northstar|

**semantic** (5 units)

|Chunk|Characters|Text|
|---|---|---|
|0|83|record_id: LOG-018 shipment_id: SHP-1018 title: Cycle count finds duplicate receipt|
|1|170|description: Warehouse system showed 50 excess units after the same advance shipping notice was received twice. The physical count matched the original shipment quantity.|
|2|64|root_cause: Duplicate receipt event lacked an idempotency check.|
|3|134|resolution: Reverse the duplicate receipt through approval; enforce unique receipt event identifiers and reconcile the physical count.|
|4|151|verification: Replay test accepted the original event and rejected the duplicate. category: Inventory priority: High hub: Rotterdam supplier: Northstar|

**structure** (11 units)

|Chunk|Characters|Text|
|---|---|---|
|0|18|record_id: LOG-018|
|1|21|shipment_id: SHP-1018|
|2|42|title: Cycle count finds duplicate receipt|
|3|170|description: Warehouse system showed 50 excess units after the same advance shipping notice was received twice. The physical count matched the original shipment quantity.|
|4|64|root_cause: Duplicate receipt event lacked an idempotency check.|
|5|134|resolution: Reverse the duplicate receipt through approval; enforce unique receipt event identifiers and reconcile the physical count.|
|6|81|verification: Replay test accepted the original event and rejected the duplicate.|
|7|19|category: Inventory|
|8|14|priority: High|
|9|14|hub: Rotterdam|
|10|19|supplier: Northstar|

Inspect whether the root cause and action are split. Search scores are computed over child text, but the extractive answer uses the full parent record. A live chunk-only chain needs either sufficient chunk evidence or explicit parent expansion.

