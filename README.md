# SupplyChainIQ-RAG: A Supply Chain & Logistics Intelligence Assistant

## Hands-On RAG Workshop with OpenAI

### Workshop Overview
SupplyChainIQ is a six-part, hands-on learning environment for building a retrieval-augmented generation system over fictional supply chain operations records. The knowledge catalog contains shipment delays, cold-chain excursions, inventory discrepancies, supplier reliability, customs documentation and warehouse handling scenarios. Each record includes a root cause, a documented response and verification evidence. The assistant retrieves precedents, cites source IDs, looks up exact shipments, filters records and counts the synthetic corpus. It does not operate a real logistics network or approve operational actions.

The workshop proceeds from representation to chunking, indexing, complete RAG, rigorous evaluation and bounded tool-using agents. It includes instructor demos, exercises with acceptance criteria, complete offline solutions, conceptual notes, a LangChain component-stack guide, post-class progression plan, and reproducible analysis artifacts. The default path is deliberately runnable without network or API keys. Optional live examples use OpenAI, LangChain, Chroma, FAISS and LlamaIndex; they must be validated in the learner's environment.

### Learning Objectives
- Generate and compare OpenAI embeddings (live) and inspect offline sparse/latent vector representations.
- Understand cosine similarity, batching, model/version compatibility and visualization.
- Compare fixed, recursive, sentence-boundary and structure-aware splitting, parent-child retrieval and MMR.
- Understand five RAG-level indexing strategies, including vector, summary, tree, keyword and hybrid fusion, and distinguish them from ANN algorithms.
- Compose a complete RAG pipeline with LCEL, source-aware prompts, output parsing, fallback and conversational history.
- Evaluate retrieval and generation separately using precision, recall, F1, MRR, evidence checks and optional LLM judges.
- Implement read-only agent tools, bounded execution, exact lookup, structured filtering, statistics and session-specific references.
- Interpret measured results, identify remaining failures and plan a responsible release.

---

## 🚀 Quick Start

### 1. Install Python 3.12 (one-time)
Python 3.12 is recommended for the full integration environment. The offline path was run on Python 3.13.5 in the build environment. Newer Python versions may have wheel or dependency compatibility issues with individual integration packages; consult their supported Python matrix rather than assuming support.

**Windows (PowerShell):**
```powershell
winget install Python.Python.3.12
py -3.12 --version
```
Alternatively, install from https://www.python.org/downloads/ and enable the PATH option when offered. Reopen the terminal before checking.

**macOS:**
```bash
brew install python@3.12
python3.12 --version
```

**Linux:** Install Python 3.12 and its venv package from your distribution's supported repositories or a trusted Python distribution. Verify with `python3.12 --version`. Avoid replacing the OS-managed Python interpreter.

### 2. Clone or open this repo
Extract the ZIP into a working directory, then:
```bash
cd SupplyChain-RAG-Workshop
```
If publishing your own repository, initialize Git and create the remote in your account before pushing. Do not commit `.env`, API keys or generated private data.

### 3. Create a virtual environment (recommended)
Windows: `py -3.12 -m venv .venv`. macOS/Linux:
```bash
python3.12 -m venv .venv
```

### 4. Activate the virtual environment
Windows PowerShell:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```
Windows CMD: `.venv\Scripts\activate.bat`. macOS/Linux:
```bash
source .venv/bin/activate
```

### 5. Install dependencies
The offline route needs NumPy, scikit-learn and Matplotlib. Use it for the included benchmark and tests.
```bash
python -m pip install --upgrade pip
python -m pip install -r requirements-offline.txt
```
For live examples install the additional full-stack requirements into a clean Python 3.12 environment:
```bash
python -m pip install -r requirements.txt
python -m pip check
```
The full dependency set has not been resolved and runtime-tested here. Integration APIs and provider models can change; check compatible package versions before using live mode. Do not assume a successful offline installation implies full integration compatibility.

### 6. Configure OpenAI API
Offline execution does not require credentials. For optional live calls copy `.env.example` to `.env` and configure:
```env
OPENAI_API_KEY=your_openai_api_key_here
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
OPENAI_CHAT_MODEL=gpt-4o-mini
```
Obtain a key from https://platform.openai.com/api-keys. Never paste the key into code, terminal logs or public issues. The `--live` flag explicitly opts in to paid calls. Imports do not initiate API requests.

### 7. Run a smoke test
```bash
python modules/1_embeddings/demo.py
python -m unittest discover -s tests -v
```
The embedding demo writes a local similarity heatmap and JSON analysis. Offline metrics use TF-IDF and SVD rather than a provider model. For the optional OpenAI example:
```bash
python modules/1_embeddings/demo.py --live
```

---

## Workshop Modules

### Module 1: Embeddings (`modules/1_embeddings/`)
**Learn:** Generate and compare representations. Sparse TF-IDF, truncated SVD, OpenAI embeddings, cosine, threshold sweeps, category filters, batching, heatmap.

**Run:**
```bash
python modules/1_embeddings/demo.py
python modules/1_embeddings/solutions.py
```
**Study:** [notes](modules/1_embeddings/notes.md) and [exercises](modules/1_embeddings/exercises.md). **Inspect:** [`analysis/01_embeddings.json`](analysis/01_embeddings.json). Each module has a separate opt-in `--live` demo; the offline solution reproduces the core exercise behavior and the notes explain additional provider-specific practice.

### Module 2: Chunking (`modules/2_chunking/`)
**Learn:** Design retrievable evidence units. Fixed, recursive, sentence-boundary, structure-aware chunking, Chroma, parent-child expansion, semantic splitting, metadata, persistence and MMR.

**Run:**
```bash
python modules/2_chunking/demo.py
python modules/2_chunking/solutions.py
```
**Study:** [notes](modules/2_chunking/notes.md) and [exercises](modules/2_chunking/exercises.md). **Inspect:** [`analysis/02_chunking.json`](analysis/02_chunking.json). Each module has a separate opt-in `--live` demo; the offline solution reproduces the core exercise behavior and the notes explain additional provider-specific practice.

### Module 3: Indexing Strategies (`modules/3_indexing/`)
**Learn:** Match knowledge structure to query type. Vector, Summary, Tree, Keyword Table and Hybrid strategies; RRF, branch factor, metadata, persistence, LlamaIndex adapters.

**Run:**
```bash
python modules/3_indexing/demo.py
python modules/3_indexing/solutions.py
```
**Study:** [notes](modules/3_indexing/notes.md) and [exercises](modules/3_indexing/exercises.md). **Inspect:** [`analysis/03_indexing.json`](analysis/03_indexing.json). Each module has a separate opt-in `--live` demo; the offline solution reproduces the core exercise behavior and the notes explain additional provider-specific practice.

### Module 4: RAG Pipeline (`modules/4_rag_pipeline/`)
**Learn:** Compose retrieval with generation. LangChain LCEL stack, grounded prompt, source formatting, fallback, response modes, streaming, history and output validation.

**Run:**
```bash
python modules/4_rag_pipeline/demo.py
python modules/4_rag_pipeline/solutions.py
```
**Study:** [notes](modules/4_rag_pipeline/notes.md) and [exercises](modules/4_rag_pipeline/exercises.md). **Inspect:** [`analysis/04_rag_pipeline.json`](analysis/04_rag_pipeline.json). Each module has a separate opt-in `--live` demo; the offline solution reproduces the core exercise behavior and the notes explain additional provider-specific practice.

### Module 5: Evaluation (`modules/5_evaluation/`)
**Learn:** Measure retrieval and generation independently. Precision@K, Recall@K, F1, MRR, evidence coverage, citation validity, latency, cost estimate, LLM judge, A/B grid and release gate.

**Run:**
```bash
python modules/5_evaluation/demo.py
python modules/5_evaluation/solutions.py
```
**Study:** [notes](modules/5_evaluation/notes.md) and [exercises](modules/5_evaluation/exercises.md). **Inspect:** [`analysis/05_evaluation.json`](analysis/05_evaluation.json). Each module has a separate opt-in `--live` demo; the offline solution reproduces the core exercise behavior and the notes explain additional provider-specific practice.

### Module 6: Agentic RAG (`modules/6_agentic_rag/`)
**Learn:** Route queries to read-only tools. Exact shipment lookup, category and priority filters, statistics, retrieval, multi-step tool calls, memory and budget limits.

**Run:**
```bash
python modules/6_agentic_rag/demo.py
python modules/6_agentic_rag/solutions.py
```
**Study:** [notes](modules/6_agentic_rag/notes.md) and [exercises](modules/6_agentic_rag/exercises.md). **Inspect:** [`analysis/06_agentic_rag.json`](analysis/06_agentic_rag.json). Each module has a separate opt-in `--live` demo; the offline solution reproduces the core exercise behavior and the notes explain additional provider-specific practice.

### Run All Modules
```bash
python experiments.py
python -m unittest discover -s tests -v
```
To run all solution scripts on macOS/Linux:
```bash
for module in 1_embeddings 2_chunking 3_indexing 4_rag_pipeline 5_evaluation 6_agentic_rag; do
  python "modules/$module/solutions.py" || exit 1
done
```
Windows PowerShell:
```powershell
$modules = @("1_embeddings", "2_chunking", "3_indexing", "4_rag_pipeline", "5_evaluation", "6_agentic_rag")
foreach ($module in $modules) {
  python "modules/$module/solutions.py"
  if ($LASTEXITCODE -ne 0) { throw "Module failed: $module" }
}
```

---

## 📁 Repository Structure
```text
SupplyChain-RAG-Workshop/
├── README.md
├── POST_CLASS_GUIDE.md
├── requirements.txt
├── requirements-offline.txt
├── .env.example
├── .gitignore
├── workshop.py                       # shared offline retrieval and metrics
├── live.py                           # opt-in provider integrations
├── experiments.py                    # repeatable offline experiment runners
├── data/
│   └── synthetic_logistics_records.json
├── modules/
│   ├── 1_embeddings/
│   │   ├── demo.py
│   │   ├── notes.md
│   │   ├── exercises.md
│   │   └── solutions.py
│   ├── 2_chunking/
│   │   ├── demo.py
│   │   ├── notes.md
│   │   ├── exercises.md
│   │   └── solutions.py
│   ├── 3_indexing/
│   │   ├── demo.py
│   │   ├── notes.md
│   │   ├── exercises.md
│   │   └── solutions.py
│   ├── 4_rag_pipeline/
│   │   ├── demo.py
│   │   ├── notes.md
│   │   ├── exercises.md
│   │   ├── solutions.py
│   │   └── langchain_component_stack_guide.md
│   ├── 5_evaluation/
│   │   ├── demo.py
│   │   ├── notes.md
│   │   ├── exercises.md
│   │   ├── solutions.py
│   │   └── evaluation_queries.json
│   └── 6_agentic_rag/
│       ├── demo.py
│       ├── notes.md
│       ├── exercises.md
│       ├── solutions.py
│       └── tools.py
├── analysis/                         # saved JSON experiment and solution outputs
│   ├── embedding_similarity.png
│   └── REPORT.md
└── tests/
    └── test_workshop.py
```

## ⚙️ Configuration
### Environment Variables
`OPENAI_API_KEY` is required only for `--live`. `OPENAI_EMBEDDING_MODEL` and `OPENAI_CHAT_MODEL` are optional. Keep `.env` local. The offline pipeline has no network dependency. The configured live model names are examples, not a claim about latest model availability.

### Model Options
The live small embedding model uses 1536 dimensions by default; the large embedding model uses 3072 by default. Changing embedding model or dimensions requires index rebuild. `gpt-4o-mini` is an example low-cost chat model; choose supported models according to task and price. Use temperature zero for baseline comparisons where supported. Provider output may still vary.

The offline engine uses TF-IDF bigrams plus a corpus-specific 12-dimensional truncated SVD for optional latent search. Scores are not comparable to actual OpenAI embeddings. All default generation is extractive from parent resolutions; no LLM claims are implied. Offline `tree` is a category-branch approximation and `summary` is exhaustive corpus retrieval, not a generated summary tree. See Module 3 for distinctions.

## 💰 Cost Estimate
Offline demos incur no model API charges. Full live costs depend on token counts, models, embedding/build calls, generation, tree/keyword construction, retries and judge calls. Example arithmetic only: 1,000 input tokens at an assumed $0.15 per million and 150 output tokens at $0.60 per million gives $0.00024 for that one model call. These rates are illustrative, not a current quote. Verify model prices at https://openai.com/pricing and set a budget before live runs. LLM-built tree and keyword indexes may use multiple calls per document. Track provider usage, not character estimates, for billing reconciliation.

## 🎯 Prerequisites
Python, basic JSON/data structures, virtual environments, and familiarity with functions and loops. For live examples use a provider account and approved API key. Understanding vectors, information retrieval and prompt engineering is helpful but the notes introduce them from first principles. All data is synthetic; no company credentials, supplier contracts or real shipping documents are needed.

## 🛠️ Troubleshooting
### Python 3.13 / 3.14 — Chroma or native dependency errors
If a native package lacks compatible wheels or Chroma raises import errors, create a Python 3.12 virtual environment and reinstall. Verify `python --version`, `python -m pip --version`, and `python -m pip check`. Do not mix system and venv packages. If full stack still fails, run offline using `requirements-offline.txt` and inspect the specific library's compatibility matrix.
### Virtual Environment Activation Fails (Windows PowerShell)
Use `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in the current session or activate via CMD. Prefer the process scope over changing machine-wide policy.
### `python` Command Not Found (Windows)
Use `py -3.12 --version` to verify installation and `py -3.12 -m venv .venv`. Reopen the terminal after installing Python.
### OpenAI API Errors
Check the key locally without printing it; verify account permissions, billing and model availability. For 429 errors reduce concurrency and use bounded backoff. Authentication and malformed requests require correction rather than endless retries. Live failures must not be interpreted as evidence that the knowledge base has no relevant records.
### Import Errors
Activate the correct environment and install the corresponding requirements. Missing `langchain`, `llama_index`, `chromadb` or FAISS affects live mode, not the offline path. Check Python version and `pip check`; resolve compatible packages in a clean environment. Do not install arbitrary packages solely to silence an import.
### Path Issues
Demo and solution scripts resolve the repository root from their own file paths, so running from the root or module directory works. The data files must remain at the documented paths. Direct interactive snippets importing `workshop` expect the repository root; Module 6 `tools` snippets expect its module directory or an explicit import path. The repository is not installed as a global package.

## 📚 Additional Resources
- LangChain: https://python.langchain.com/docs/
- LlamaIndex: https://docs.llamaindex.ai/
- FAISS: https://github.com/facebookresearch/faiss
- Chroma: https://docs.trychroma.com/
- OpenAI API: https://platform.openai.com/docs
- Information Retrieval: https://nlp.stanford.edu/IR-book/
- Post-class learning: [POST_CLASS_GUIDE.md](POST_CLASS_GUIDE.md)
- Component walkthrough: [LangChain component stack](modules/4_rag_pipeline/langchain_component_stack_guide.md)

## 🤝 Contributing
Use synthetic or explicitly approved data. Include tests and row-level evaluation changes with a retrieval modification. Keep labels stable when comparing configurations and add new fixtures for discovered failures. Use a separate holdout for generalization. Do not commit credentials, real shipment data or unsupported performance claims. Explain whether a change affects offline or live mode, and report skipped integration tests.

## 📄 License
Workshop code and synthetic examples are provided for learning and adaptation. Third-party libraries remain under their respective licenses. No external source corpus or binary artifacts are redistributed.

---

## Observed analysis summary
The packaged offline baseline evaluated 15 positive queries over 20 synthetic records with k=3. Macro precision **44.4%**, recall **100.0%**, F1 **60.0%**, MRR **1.000**. Exact reference-fact coverage **100.0%** and exact citation validity **100.0%** measure the extractive implementation, not LLM semantic quality. The deterministic router selected the expected tool sequences for **7/7** test scenarios. The separate four-question unsupported-query set abstained on **3/4**; a fuel-surcharge query received unrelated evidence. The corpus is too small and tuned to support claims of real-world generalization.

Read [the analysis report](analysis/REPORT.md) and each module's notes for measured rows, evidence, configuration details and failure interpretation. Optional OpenAI generation, LlamaIndex indexing, Chroma/FAISS, semantic judging and live function calling were not runtime-tested. The offline regression gate is not a production release gate.

**Regression verification:** all six offline demos and six solution scripts completed; 21 tests passed and one expected failure was recorded (22 tests total). See [test results](analysis/test_results.txt). The included GitHub Actions workflow is provided for offline regression runs but was not executed on GitHub.

## Amazon / AWS engineering — repository-specific visual gallery

**Amazon fulfillment and AWS logistics knowledge assistant.** Reuse six-part workshop, synthetic shipment precedents, exact tools, retrieval evaluation and bounded agent loop. Do not imply access to Amazon fulfillment internal data.

Independent adaptation designs; no internal Amazon architecture, live access, deployment or measured outcomes claimed. Verify region, IAM and API compatibility before implementation.

### 01. Fulfillment knowledge corpus

![SupplyChain-RAG-Workshop: Fulfillment knowledge corpus](docs/graphics/amazon-aws/01-fulfillment-knowledge-corpus.svg)

**Concept and step-by-step workflow:** Normalize fictional warehouse/shipment records, preserve record IDs, retrieve comparable incident precedents with response and verification evidence.

**Diagram reading guide:** Synthetic shipment record → Root cause and response → Evidence chunk → Vector index → Cited precedent. Arrows describe processing order; parallel tasks and alternatives follow the workflow explanation.

**How to adapt the current repository:** Retain current workshop chunks and index; add optional Bedrock embeddings or Knowledge Bases adapter for same synthetic corpus.

**Expected outputs, failure handling and validation:** Test exact shipment identifiers and unsupported claims; no real shipment lookup.

### 02. Warehouse dependency reasoning

![SupplyChain-RAG-Workshop: Warehouse dependency reasoning](docs/graphics/amazon-aws/02-warehouse-dependency-reasoning.svg)

**Concept and step-by-step workflow:** Connect synthetic stock, shipment and exception records by explicit keys; retrieve related causes and responses rather than invent operational links.

**Diagram reading guide:** Order reference → Inventory node → Shipment route → Exception record → Evidence path. Arrows describe processing order; parallel tasks and alternatives follow the workflow explanation.

**How to adapt the current repository:** Add optional typed graph projection and Neptune Analytics exercise while keeping original RAG workshop intact.

**Expected outputs, failure handling and validation:** Unknown relation stays unknown; no access to Amazon internal warehouse topology.

### 03. Exact tool versus semantic lookup

![SupplyChain-RAG-Workshop: Exact tool versus semantic lookup](docs/graphics/amazon-aws/03-exact-tool-versus-semantic-lookup.svg)

**Concept and step-by-step workflow:** Route exact shipment ID to deterministic lookup, policy question to semantic retrieval; combine only relevant verified results.

**Diagram reading guide:** User query → Identify exact ID or semantic issue → Shipment tool or RAG → Validate evidence → Answer. Arrows describe processing order; parallel tasks and alternatives follow the workflow explanation.

**How to adapt the current repository:** Reuse existing tool-using agent exercise; expose fictional read tools through optional AgentCore Gateway mock.

**Expected outputs, failure handling and validation:** Missing shipment returns not found; no real operational action.

### 04. Supplier disruption scenario

![SupplyChain-RAG-Workshop: Supplier disruption scenario](docs/graphics/amazon-aws/04-supplier-disruption-scenario.svg)

**Concept and step-by-step workflow:** Retrieve precedents, check cold-chain and customs constraints and explain uncertainty; human review remains required for changes.

**Diagram reading guide:** Fictional exception → Retrieve similar records → Filter by handling constraint → Compare documented responses → Review recommendation. Arrows describe processing order; parallel tasks and alternatives follow the workflow explanation.

**How to adapt the current repository:** Reuse metadata filtering and source evidence; add hypothetical Amazon-style logistics vocabulary without importing private data.

**Expected outputs, failure handling and validation:** No shipment reroute or promised recovery; conflicting precedents are disclosed.

### 05. Event-driven ingestion extension

![SupplyChain-RAG-Workshop: Event-driven ingestion extension](docs/graphics/amazon-aws/05-event-driven-ingestion-extension.svg)

**Concept and step-by-step workflow:** Stage event with stable record ID, process idempotently, validate schema and update versioned index; retain original source.

**Diagram reading guide:** Synthetic shipment event → S3 staging → SQS processing → Validated document revision → Index update. Arrows describe processing order; parallel tasks and alternatives follow the workflow explanation.

**How to adapt the current repository:** Add optional AWS event-driven lab using S3/SQS and worker; keep workshop runnable locally and use synthetic data only.

**Expected outputs, failure handling and validation:** Duplicate events and failed extraction cannot silently corrupt index.

### 06. Logistics RAG evaluation

![SupplyChain-RAG-Workshop: Logistics RAG evaluation](docs/graphics/amazon-aws/06-logistics-rag-evaluation.svg)

**Concept and step-by-step workflow:** Evaluate retrieval and answer grounding independently with labeled synthetic exceptions; inspect exact tool calls and refusals.

**Diagram reading guide:** Golden questions → Record recall → Citation precision → Tool route accuracy → Workshop report. Arrows describe processing order; parallel tasks and alternatives follow the workflow explanation.

**How to adapt the current repository:** Extend workshop evaluation exercises with mock Bedrock retrieval and CloudWatch trace export as optional demonstration.

**Expected outputs, failure handling and validation:** No measured Amazon fulfillment benchmark or live data integration.

References: [Bedrock Knowledge Bases](https://docs.aws.amazon.com/bedrock/latest/userguide/knowledge-base.html) · [Neptune Analytics](https://docs.aws.amazon.com/neptune-analytics/latest/userguide/what-is-neptune-analytics.html) · [AgentCore](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/).
