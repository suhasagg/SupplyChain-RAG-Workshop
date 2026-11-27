# SupplyChainIQ — Reproducible Offline Analysis

## Scope and methodology
The corpus contains 20 fictional records and 15 positive development queries. Default mode uses TF-IDF plus a corpus-specific SVD, unique-parent retrieval and extractive resolutions. No external APIs were called. All configuration comparisons share the same corpus and labels. These are development-set results; no independent holdout or production data was used.

Corpus SHA-256: `2ed5bf6659f5340f1a76b3b1f32ddc65c073d389532437ccbf00c3d67c1727ca`  
Label SHA-256: `69899ca873d1a838eb1419bc2c136e19ee8191011d390c6e6e915a4cdb23b872`

## Baseline (vector, k=3)

|Metric|Value|Meaning|
|---|---|---|
|precision|0.4444|Relevant unique parents / requested k|
|recall|1.0000|Coverage of labeled relevant parents|
|f1|0.6000|Mean per-query harmonic mean|
|mrr|1.0000|First relevant rank|
|hit|1.0000|At least one relevant source|
|exact_fact_coverage|1.0000|Literal reference phrase coverage|
|extractive_groundedness|1.0000|Copied resolution-span check; not semantic faithfulness|
|citation_valid|1.0000|Exact extractive citation-span match|
|latency_ms|0.3574|Local retrieval and extraction mean; environment specific|
|estimated_context_words|169.3333|Full parent evidence words; not provider tokens|

## Retrieval configurations

|Method|k|Precision|Recall|F1|MRR|Parent words|
|---|---|---|---|---|---|---|
|vector|1|1.000|0.833|0.889|1.000|78.467|
|vector|3|0.444|1.000|0.600|1.000|169.333|
|vector|5|0.267|1.000|0.413|1.000|174.067|
|vector|7|0.190|1.000|0.315|1.000|174.067|
|hybrid|1|1.000|0.833|0.889|1.000|78.467|
|hybrid|3|0.444|1.000|0.600|1.000|231.333|
|hybrid|5|0.267|1.000|0.413|1.000|350.600|
|hybrid|7|0.190|1.000|0.315|1.000|452.867|
|keyword|1|1.000|0.833|0.889|1.000|78.467|
|keyword|3|0.444|1.000|0.600|1.000|234.733|
|keyword|5|0.267|1.000|0.413|1.000|351.467|
|keyword|7|0.190|1.000|0.315|1.000|455.733|
|latent|1|1.000|0.833|0.889|1.000|78.467|
|latent|3|0.444|1.000|0.600|1.000|231.533|
|latent|5|0.267|1.000|0.413|1.000|387.200|
|latent|7|0.190|1.000|0.315|1.000|525.133|

## Chunking analysis

|Strategy|Size|Chunks|Recall|MRR|Mean child words|Mean parent words|
|---|---|---|---|---|---|---|
|fixed|180|84|1.000|0.967|64.133|215.400|
|fixed|350|41|1.000|1.000|101.933|185.867|
|fixed|550|39|1.000|1.000|158.200|185.067|
|recursive|180|86|1.000|1.000|59.600|205.600|
|recursive|350|41|1.000|1.000|101.067|185.867|
|recursive|550|39|1.000|1.000|156.333|185.067|
|semantic|180|93|1.000|0.933|47.533|211.267|
|semantic|350|42|1.000|1.000|97.067|190.600|
|semantic|550|39|1.000|1.000|150.467|179.800|
|structure|180|220|1.000|0.967|41.133|231.733|
|structure|350|220|1.000|0.967|41.133|231.733|
|structure|550|220|1.000|0.967|41.133|231.733|

## Indexing analysis

|Method|k|Precision|Recall|MRR|
|---|---|---|---|---|
|vector|3|0.444|1.000|1.000|
|summary|20|0.067|1.000|0.276|
|tree|3|0.444|1.000|1.000|
|keyword|3|0.444|1.000|1.000|
|hybrid|3|0.444|1.000|1.000|
|latent|3|0.444|1.000|1.000|

Summary is exhaustive, not directly comparable at k=3. Tree is a category approximation. Hybrid scores use RRF scale.

## Unsupported-query results

|Question|Abstained|Sources|
|---|---|---|
|What is the orbital radius of Neptune?|True|none|
|How to tune a violin?|True|none|
|What is the current fuel surcharge for carrier X?|False|LOG-014|
|Give a legal ruling on international tariffs.|True|none|

The fuel-surcharge question is a hard negative; the returned historical record does not contain the current rate. This is a remaining scope/abstention failure.

## Agent tool selection

|Query|Expected|Observed|Pass|
|---|---|---|---|
|How to resolve damaged cartons?|search_records|search_records|True|
|Find SHP-1002|lookup_shipment|lookup_shipment|True|
|What about that shipment?|lookup_shipment|lookup_shipment|True|
|List critical Cold Chain records|filter_records|filter_records|True|
|How many records are in each category?|statistics|statistics|True|
|Find SHP-1002 and explain the issue|lookup_shipment, search_records|lookup_shipment, search_records|True|
|Find LOG-999|lookup_record|lookup_record|True|

Offline routing is deterministic. No live model tool accuracy or final answer judge scores are claimed.

## Release interpretation
The positive-query regression gate passes. This does not authorize production release. The precision and negative-query issues require relevance filtering and scope validation; semantic judging and live dependency integration remain untested. Use an independently labeled holdout, verify source-span support, test authorization and privacy, and measure realistic live latency/cost before deployment.

## Reproduce
```bash
python experiments.py
python -m unittest discover -s tests -v
```
All JSON files contain row-level results or tool traces. Local latency measurements fluctuate. Inspect module notes for detailed per-query interpretation.

## Regression verification
All six demos and six solution scripts executed offline from their respective module directories. The unit suite ran 22 tests: 21 passed, one expected failure for the hard-negative scope issue. See `test_results.txt`. All Python files passed syntax compilation. The optional live provider path was not executed.
