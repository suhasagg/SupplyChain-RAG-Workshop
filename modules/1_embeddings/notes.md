# Module 1: Text Embeddings

> **Execution modes.** The default experiments are offline, use TF-IDF and truncated SVD rather than OpenAI embeddings, and produce extractive answers from fictional records. `--live` enables paid provider-backed examples when optional dependencies and credentials are installed. Offline scores are not evidence of live semantic quality. All source and query IDs refer to the synthetic corpus.


## Introduction
The task is not to forecast freight or calculate duties; it is to find a relevant historical operating record when a planner describes a problem. “A ship missed the gate deadline” and “Ocean freight rollover at origin” refer to overlapping operational concepts even though their wording differs. An embedding is a numerical representation used to compare those descriptions. A retrieved record is a candidate source, not an answer or authorization. The dataset contains 20 independent reports across transport, warehouse, inventory, cold chain, customs and suppliers. Inspect LOG-001 and LOG-008: both discuss missed timing milestones, but only the first concerns the vessel cutoff. That distinction matters in top-k evaluation.

## What Are Embeddings?
### Definition
An embedding maps text x to a vector f(x) in R^d. A learned model can place paraphrases close together; the coordinates do not have a fixed human-readable meaning. In an offline TF-IDF model, by contrast, coordinates correspond to terms and bigrams, and a rare term such as “transshipment” can carry large weight. Truncated singular value decomposition projects that sparse matrix into a lower-dimensional latent representation, capturing some corpus-specific co-occurrence. It is not a pretrained semantic model and its behavior changes when the corpus is refit. Never mix vectors produced by different models, revisions, preprocessing rules or dimensionality.
### Why Embeddings Matter
Exact match helps retrieve a shipment ID, but query wording varies between a broker, warehouse operator and planner. Similarity ranking gives a common interface for comparing descriptions. A good embedding still cannot guarantee a correct operational conclusion. Exact IDs, metadata, scope restrictions and reranking supplement semantic retrieval. Evaluate the entire chain rather than treating high cosine as proof.

## OpenAI Embeddings
### Available Models
`text-embedding-3-small` has a default output size of 1536; `text-embedding-3-large` has a default output size of 3072. Both support configurable dimensions via the provider API; use the same configuration for document and query vectors. Shorter vectors reduce storage and distance calculations but may lower recall. Treat model names as configurable and verify current availability and input limits before deployment.
### How to Generate Embeddings
```python
# In the repository root, after installing requirements and configuring .env:
from live import embeddings
from workshop import load_records, text
encoder = embeddings()
query_vector = encoder.embed_query('container missed vessel cutoff')
document_vectors = encoder.embed_documents([text(r) for r in load_records()])
assert len(document_vectors[0]) == len(query_vector)
```
Batch requests reduce network round trips, but respect provider input and batch limits. On 429 responses use bounded backoff with jitter; do not retry indefinitely. Validate each result count and order before attaching record IDs. A failed batch should not leave partially indexed records without provenance. Use one stable model identity per index. Changes to preprocessing or dimensions require a separate version or rebuild.

## Similarity Metrics
### Cosine Similarity
For nonzero a and b, cosine = dot(a,b)/(norm(a) norm(b)); for unit vectors it equals the dot product. The value is a geometric measure, not a calibrated probability. For a=(1,2,0) and b=(2,1,0), cosine=4/5=0.8. A zero vector has no defined direction; the workshop avoids division by zero and treats no overlap as no candidate. Cosine can be negative for dense embeddings; sparse nonnegative TF-IDF cosine stays between zero and one. Distance often equals 1-cosine, so lower is better. Check the backend before applying thresholds.
```python
import numpy as np
from workshop import Search
s = Search()
q = s.vectorizer.transform(['container missed cutoff'])
scores = (s.matrix @ q.T).toarray().ravel()
order = np.argsort(-scores)
print([(s.docs[i]['id'], round(float(scores[i]), 4)) for i in order[:3]])
```
### Other Metrics
Euclidean distance measures geometric separation; when both vectors are unit normalized, squared L2 distance equals 2-2cosine. Inner product emphasizes magnitude unless normalized. Manhattan distance is rarely the default for modern dense retrieval. For exact-ID queries use a keyed lookup or keyword filter, not embedding distance. Similarity scores from different backends or embedding models are not directly comparable.

## Embedding Best Practices
### 1. Text Preprocessing
Preserve negation, numeric units, shipment IDs and operational codes. Remove boilerplate only after confirming it does not carry meaning. `9 C` and `2–8 C` must not be conflated. Store raw and normalized versions separately. The offline tokenization uses lowercase word tokens, selected stopwords and a small synonym map. That is a teaching design, not a production multilingual tokenizer. Avoid including sensitive addresses or contractual rates without permission.
### 2. Optimal Text Length
Short records combine a title, observations, root cause, approved response and verification. A title alone lacks detail; a large report may dilute the relevant passage. Module 2 compares sizes and boundaries. When embedding long documents, respect token budgets and retain stable parent IDs. If information is split across chunks, retrieval may need adjacent or parent context.
### 3. Batch Processing
```python
from workshop import Search, load_queries
from time import perf_counter
s=Search(); qs=[q['question'] for q in load_queries()]
t=perf_counter(); s.vectorizer.transform(qs); print('batch',perf_counter()-t)
t=perf_counter(); [s.vectorizer.transform([q]) for q in qs]; print('single',perf_counter()-t)
```
This measures local transformation overhead, not an API throughput promise. For live workloads bound batch size by tokens, handle rate limits, and retry only idempotent operations. Use backpressure if the index cannot ingest at the embedding service rate.
### 4. Caching Strategy
Cache document vectors by content hash, preprocessing version, embedding model and dimensionality. Include tenant/access partition in cache identity. Never cache permission decisions across users. A revision to a packing list should invalidate the vector for the changed content. A query cache can retain sensitive text; use expiration, access control and careful deletion. Avoid relying on the hash alone without source-version metadata.

## Visualizing Embeddings
### The Challenge
A 1536-dimensional vector cannot be drawn directly. PCA, t-SNE and UMAP compress geometry; their plots may emphasize local or global structure differently. A visually tight cluster is not proof of retrieval quality. t-SNE can change with seed or perplexity and distort distances. Prefer exact pairwise similarities for a small corpus and use a projection only for exploration.
### Similarity Matrices
The generated `analysis/embedding_similarity.png` is a 20×20 cosine heatmap for the offline corpus. The diagonal is approximately 1 for normalized nonzero rows. Off-diagonal blocks can indicate repeated vocabulary; isolate LOG-002 and LOG-011 to examine cold-chain vocabulary, or LOG-005 and LOG-012 to examine customs documents. Do not assume same-category records are interchangeable.
```python
from workshop import Search
s=Search()
heatmap=(s.matrix @ s.matrix.T).toarray()
print(heatmap.shape)
```

## Common Pitfalls
### 1. Comparing Different Models
Keep vector model and version in index metadata. A shape match alone does not guarantee a compatible representation. Rebuild or maintain two indexes when migrating models, then compare using an unchanged benchmark and a separate holdout.
### 2. Ignoring Token Limits
Measure provider tokens rather than characters. Long evidence may be silently truncated by some clients or rejected. Split before indexing and preserve units and table headings.
### 3. Over-Embedding
Do not embed every duplicate event if only a canonical approved record is required. Use deduplication, document revision tracking and retention policies. Exact lookups and statistics do not require embeddings.
### 4. Not Handling Rate Limits
Cap concurrency, use bounded retries, preserve partial results only with explicit state and do not expose API keys. Monitor timeouts and embedding failures separately from retrieval misses. A retry should not create duplicate chunk IDs.

## Real-World Applications
### 1. Semantic Search
A planner searches for “refrigerated trailer lost power during dwell.” Retrieve LOG-011, then inspect the logger and power handover evidence; LOG-002 may provide related quarantine controls but is not the same incident.
### 2. Clustering
Group documents by latent or dense vectors for exploration, label clusters using representative records, and compare with metadata categories. An unsupervised cluster is not a supervised classification result. Outliers may be mislabeled or genuinely unusual; sample them before using them to drive business decisions.
### 3. Anomaly Detection
Compare a new record to nearest approved precedents. Low similarity can indicate novelty, missing vocabulary or sparse text. It does not establish a fraud or damage incident. Use a reviewer and a defined threshold validation set.

## Performance Considerations
### Cost Optimization
Dimension reduction decreases vector bytes: float32 storage is approximately N×d×4 before indexing overhead. For 100,000 vectors at 1536 dimensions, raw storage is about 614 MB (decimal). At 512 dimensions it is about 205 MB. These are illustrative arithmetic estimates, not measured Chroma disk consumption. Embed documents once per version. Store token usage separately from query costs.
### Speed Optimization
Precompute document vectors, use vectorized operations, batch compatible requests and monitor p50/p95 at expected concurrency. For small corpora flat scans are often adequate. Use ANN only when measured latency or scale warrants it; index construction and recall loss introduce trade-offs. For large corpora do not compute a full pairwise similarity matrix without sampling because its memory grows quadratically.

## Evaluation Metrics
### Embedding Quality
Measure recall, precision, MRR and category-specific failures using labeled query/document pairs. Evaluate paraphrases, exact IDs, misspellings and out-of-scope questions. Compare retrieval scores at equal k and the same document granularity. A high similarity for irrelevant records indicates a ranking or scope problem. Calibrate thresholds on held-out positives and negatives; low scores may be legitimate rare requests.

## Advanced Topics
### 1. Fine-Tuning Embeddings
Training pairs can distinguish a vessel rollover from a missed truck appointment. Use positives and hard negatives from similar categories. Split by shipment or document family to avoid data leakage. Benchmark cost and generalization; small domain corpora may be too limited for tuning. A cross-encoder reranker is another approach when the first-stage retriever has high recall but low precision.
### 2. Multimodal Embeddings
Warehouse images, scanned packing lists and inspection photos require an approved model and OCR pipeline. CLIP-style encoders can map images and text to a shared space, but text-only embeddings cannot directly compare pixels. Store evidence coordinates and distinguish model interpretation from inspection approval. Review privacy and copyright on source images.
### 3. Dynamic Embeddings
Contextualize a document with section headings or a short parent description before embedding. Preserve the original evidence text for generation and citations. Context enrichment changes index semantics, so version it and measure the gain. Re-embedding on every query is rarely necessary for immutable records.

## References
- OpenAI embeddings guide: https://platform.openai.com/docs/guides/embeddings
- scikit-learn TF-IDF: https://scikit-learn.org/stable/modules/feature_extraction.html
- NumPy linear algebra: https://numpy.org/doc/stable/reference/routines.linalg.html

## Next Steps
Run the demo and solutions, inspect the heatmap and compare threshold, k and model choices. Carry the same record IDs and benchmark into Module 2; changing the dataset and strategy together makes the result difficult to interpret.
## Reproducible experiment results

|Representation|Precision@3|Recall@3|MRR|
|---|---|---|---|
|vector|0.444|1.000|1.000|
|latent|0.444|1.000|1.000|
|keyword|0.444|1.000|1.000|

The sparse shape is [20, 1805] and latent dimension is 12. The batch timing is 0.888 ms versus 2.801 ms for individual transformations; local timings fluctuate.

### Query: What should planning do when a container misses its ocean vessel cutoff?

|Representation|Rank|Record|Score|Title|
|---|---|---|---|---|
|sparse|1|LOG-001|0.2398|Ocean freight rollover at origin|
|sparse|2|LOG-008|0.0539|Late truck arrival at distribution hub|
|sparse|3|LOG-004|0.0473|Supplier delivery misses due to capacity|
|sparse|4|LOG-014|0.0457|Ocean carrier ETA unreliable after transshipment|
|sparse|5|LOG-002|0.0406|Chilled shipment temperature excursion|
|latent|1|LOG-001|0.9721|Ocean freight rollover at origin|
|latent|2|LOG-014|0.7786|Ocean carrier ETA unreliable after transshipment|
|latent|3|LOG-008|0.3951|Late truck arrival at distribution hub|
|latent|4|LOG-004|0.2986|Supplier delivery misses due to capacity|
|latent|5|LOG-011|0.1620|Reefer power disconnected during dwell|

Compare the first relevant ID and false positives. If a query has no evidence, a nonzero score is not sufficient to justify an answer. Inspect the text rather than choosing whichever numerical score is higher across different representations.

### Query: A ship missed the gate deadline

|Representation|Rank|Record|Score|Title|
|---|---|---|---|---|
|sparse|1|LOG-001|0.2065|Ocean freight rollover at origin|
|sparse|2|LOG-008|0.0520|Late truck arrival at distribution hub|
|latent|1|LOG-001|0.9715|Ocean freight rollover at origin|
|latent|2|LOG-014|0.6750|Ocean carrier ETA unreliable after transshipment|
|latent|3|LOG-008|0.5234|Late truck arrival at distribution hub|
|latent|4|LOG-020|0.1807|Last-mile delivery proof not uploaded|
|latent|5|LOG-010|0.1294|Supplier quality certificate missing|

Compare the first relevant ID and false positives. If a query has no evidence, a nonzero score is not sufficient to justify an answer. Inspect the text rather than choosing whichever numerical score is higher across different representations.

### Query: Temperature logger went outside spec

|Representation|Rank|Record|Score|Title|
|---|---|---|---|---|
|sparse|1|LOG-002|0.2721|Chilled shipment temperature excursion|
|sparse|2|LOG-011|0.1624|Reefer power disconnected during dwell|
|sparse|3|LOG-019|0.1102|Packaging humidity during cold-chain transfer|
|latent|1|LOG-002|0.9611|Chilled shipment temperature excursion|
|latent|2|LOG-011|0.8722|Reefer power disconnected during dwell|
|latent|3|LOG-019|0.6579|Packaging humidity during cold-chain transfer|
|latent|4|LOG-005|0.1030|Customs hold for classification mismatch|
|latent|5|LOG-014|0.0541|Ocean carrier ETA unreliable after transshipment|

Compare the first relevant ID and false positives. If a query has no evidence, a nonzero score is not sufficient to justify an answer. Inspect the text rather than choosing whichever numerical score is higher across different representations.

### Query: What is the orbital period of Neptune?

|Representation|Rank|Record|Score|Title|
|---|---|---|---|---|


Compare the first relevant ID and false positives. If a query has no evidence, a nonzero score is not sufficient to justify an answer. Inspect the text rather than choosing whichever numerical score is higher across different representations.

### Corpus catalog and embedding boundaries

|ID|Title|Category|Shipment|Hub|Priority|
|---|---|---|---|---|---|
|LOG-001|Ocean freight rollover at origin|Transport|SHP-1001|Singapore|High|
|LOG-002|Chilled shipment temperature excursion|Cold Chain|SHP-1002|Rotterdam|Critical|
|LOG-003|Inventory count mismatch on aisle B|Inventory|SHP-1003|Pune|High|
|LOG-004|Supplier delivery misses due to capacity|Supplier|SHP-1004|Pune|High|
|LOG-005|Customs hold for classification mismatch|Customs|SHP-1005|Rotterdam|Critical|
|LOG-006|Damaged cartons from double stacking|Warehouse|SHP-1006|Singapore|Medium|
|LOG-007|Forecast bias creates excess stock|Inventory|SHP-1007|Rotterdam|Medium|
|LOG-008|Late truck arrival at distribution hub|Transport|SHP-1008|Pune|High|
|LOG-009|Warehouse pick wrong SKU variant|Warehouse|SHP-1009|Rotterdam|High|
|LOG-010|Supplier quality certificate missing|Supplier|SHP-1010|Singapore|Critical|
|LOG-011|Reefer power disconnected during dwell|Cold Chain|SHP-1011|Singapore|Critical|
|LOG-012|Missing packing list delays clearance|Customs|SHP-1012|Pune|High|
|LOG-013|Safety stock below reorder threshold|Inventory|SHP-1013|Singapore|High|
|LOG-014|Ocean carrier ETA unreliable after transshipment|Transport|SHP-1014|Rotterdam|Medium|
|LOG-015|Dock congestion due to appointment overlap|Warehouse|SHP-1015|Pune|Medium|
|LOG-016|Supplier OTIF reporting inconsistency|Supplier|SHP-1016|Rotterdam|Medium|
|LOG-017|Export invoice currency discrepancy|Customs|SHP-1017|Singapore|Medium|
|LOG-018|Cycle count finds duplicate receipt|Inventory|SHP-1018|Rotterdam|High|
|LOG-019|Packaging humidity during cold-chain transfer|Cold Chain|SHP-1019|Pune|Medium|
|LOG-020|Last-mile delivery proof not uploaded|Transport|SHP-1020|Singapore|Medium|

