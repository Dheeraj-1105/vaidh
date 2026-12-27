# Vaidh | Local legal evidence review

Local CPU application for the Exploration Lab applied AI assignment. Uses the fictional supplied cases only. It has no paid API, account dependency or production authentication. AI assistance was used in development, documentation and label review; the candidate should inspect and understand all examples and results.

## Installation and startup

Use 64-bit Python 3.11 or 3.12 on Windows or Linux. A laptop with 16 GB RAM and CPU is sufficient for the small BERT model. Install Tesseract with English and Hindi packs; tesseract --list-langs must include eng and hin. On Windows install in C:\Program Files\Tesseract-OCR or add Tesseract to PATH.

Extract the submitted code ZIP. Place the original Applied_AI_Student_Pack ZIP beside setup_data.py, or copy its data directory beside app.py. The original student dataset is not duplicated in the submission. In PowerShell:

    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    python setup_data.py
    python -m pip install -r requirements.txt
    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements-pretrained.txt
    python app.py

Open http://127.0.0.1:8000. Existing saved rank.joblib and bert_roles are loaded; no online model download is needed for inference. The index is built from all 244 supplied records on startup. First installation needs internet for dependencies. The model checkpoint occupies about 18 MB, PyTorch and dependency downloads are larger. The candidate's CPU fine-tuning took about four minutes; model setup and index preparation time depend on hardware. Stop with Ctrl+C; restart to reset the in-memory demo, caches and current response v1. Use only the provided model files from trusted sources.

## Reproduce training and evaluation

Stop the app first. To reproduce both ranking configurations and the selected pretrained checkpoint:

    python ranker.py
    python train_pretrained.py
    python measure.py
    python measure_ocr.py
    python evaluate.py
    python verify.py
    python generate_report.py

Fine-tuning downloads the public model google/bert_uncased_L-2_H-128_A-2 at revision 30b0a37 if absent locally. Training uses only the train split, dev selects checkpoint, and public_eval is used once for measurement. Initial model uses the same pretrained architecture with a random 12-way head. Public results do not update weights. Keep roles_bert.json with bert_roles; both are required. Do not use the fallback local development SVD model for the final submission. Exact package versions from the candidate machine are recorded in environment_versions.json. Training logs and predictions are JSON/JSONL. Optional browser smoke test requires pip install playwright and python -m playwright install chromium, then python smoke.py while the server runs.

## Features and evidence

- Files: native PDF extraction with OCR fallback, both synthetic scans, Amount/Date/Reference/Law/Party patterns and clickable source evidence. SHA-256 duplicate checks and version-aware original links. Preview of one additional PDF per client, first page only; upload does not auto-replace party evidence. Known private hashes from the other matter are rejected. Readable Hindi statute output still has OCR errors. measure_ocr.py uses identical normalisation on prediction/reference and CER on the supplied scans.
- Review: side-by-side party claims with missing payment date stored as None. Corrected reply is selected explicitly and old citation retains the original. Claim checker C01-C09 validates citation, attribution, supported details and client scope. Unknown paraphrases need review. Client A's predicted contextual roles are rendered with exact source offsets. minute_review.py groups explicit commitments, preserves unknown owner/deadline, and uses later context for proposal resolution. Model labels remain unchanged for evaluation. Cancellation rules are conservative and may need manual review for unfamiliar language.
- Research: typed or petition-derived query. BM25 sparse, SVD dense (128 dimensions), reciprocal-rank Hybrid with diversity preference. Uses 200-word windows with 85-word overlap. Filters apply before ranking and graph retrieval. Rank1 and Rank2 reorder the same top-20 pool with logistic models and a fixed shared retrieval prior; Rank2 adds phrase coverage. Checked examples and reasons are in pairs.jsonl; family-disjoint fit/dev and validation MRR in training.json. Method reference https://scikit-learn.org/stable/modules/linear_model.html#logistic-regression. Public score matching uses exact document ID/hash and at least 50% reference span overlap in first five results. Baseline and revised runs are preserved. Graph uses ten judgment mentions and one statute; shows exact evidence and applies filters. Linked extractive answers may miss relevant contrary text, and court opinions and party arguments are shown as excerpts, without current-law certification.
- Evaluation: compare retrieval, rerank, graph off/on, claim checks, both BERT per-class metrics, OCR CER, and benchmark. Live bounded 128-entry cache in search.Library.cached_rank stores only shared rank indices/paths with per-client/version/query/filter/mode keys. evaluate.py runs same ten Hybrid questions three times with and without cache, reports mean and median time, hits, end RSS and identical top-20 quality. RSS is a point measurement. Caching does not speed up all first requests. The BERT logs/predictions and technical report use actual laptop runs.
- Client separation is enforced at source/file lookup, upload, meeting and evaluation. It is a demonstration folder filter, not authentication or a system suitable for actual client data. Simulate unreadable PDF demonstrates structured failure handling.

## Deliverables

The code ZIP includes checkpoints, checked pairs, reproduction scripts, predictions, logs and Technical_Report.pdf (two pages). The assignment PDF, supplied data and installed environment are excluded. The separate demo video and handwritten PDF must be recorded and written by the candidate. See DEMO.md and UPGRADE_V3.md.
