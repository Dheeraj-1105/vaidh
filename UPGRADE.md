# Vaidh v2 update

This ZIP is an overlay for the verified Vaidh v1 folder. Stop the server with Ctrl+C. Keep a copy of v1 or use the previously downloaded v1 ZIP. Extract all files from this ZIP into D:\Vaidh and replace matching filenames. Leave your existing data directory, original pack and .venv untouched. The updated app can run immediately using the existing dependencies and bundled local baseline meeting model.

## Recommended Windows sequence

In the existing activated PowerShell terminal, run:

    python -m pip check
    python measure_ocr.py
    python evaluate.py
    python verify.py
    python app.py

Open http://127.0.0.1:8000 and inspect Research and Evaluation. Local results overwrite the current machine measurements in results.json. The original v1 measurements remain in baseline/results.json. The evaluation uses the same matching rule, predetermined BM25 parameters, and fixed ranking blend. Prior public results informed the decision to investigate redundancy; no setting was chosen by comparing this revision's public scores. The private evaluator remains the independent test.

## Pretrained contextual meeting model (next required experiment)

The original local SVD model remains available as a baseline. It does not establish fine-tuning an externally pretrained language model. The new training script explicitly uses Google's small BERT (2 layers, hidden size 128). First run requires internet to download the public model and Python packages. No private transcripts are uploaded. The script trains on CPU, trains both encoder and 12-way head, selects the best epoch on the dev set, then evaluates the initial and selected checkpoints on public_eval.

With the application stopped:

    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    python -m pip install -r requirements-pretrained.txt
    python train_pretrained.py

The pretrained model is approximately 18 MB; PyTorch is a much larger dependency. Training time depends on CPU. The script prints each dev epoch and final public macro-F1 and saves bert_roles, roles_bert.json and four prediction files. Do not claim these results until the training has run. On completion restart python app.py; the app activates the checkpoint and its matching evaluation report. If training fails, the baseline remains available. The report and handwritten answers should be updated only after real runs. To revert activation, rename roles_bert.json and restart. For reproducibility, keep the exact downloaded model revision, dependency versions, log and checkpoint. Use only the supplied fictional data.

## v2 design changes

- Sparse is now BM25 (k1=1.2, b=.75). Dense remains 128-dimensional latent semantic indexing. Hybrid uses reciprocal rank fusion plus a fixed first-five diversity heuristic. Rank1 learns three lexical features, Rank2 adds local adjacent-token coverage. Both use the same candidate pool and fixed 65% learned probability / 35% reciprocal retrieval prior. Validation MRR was tied; keep Rank1 using the predetermined tie rule.
- Preserve v1 metrics for comparison. New Sparse MRR improved; Hybrid trades some reference recall for higher MRR; both updated rerankers still trail Hybrid in Recall@5. These are honest negative results. Do not tune using the public references. 
- Source answer sentences have exact character offsets, are de-duplicated and selected from the full retrieved pool with diversity preference. Extraction can still miss an important qualification; verify source context.
- All result cards include source offsets and date where available. Evaluation shows baseline/current metrics and per-role metrics; claim tables scroll on small viewports. Client B cannot open Client A evaluation or minutes.
- The optional OCR measurement uses identical normalisation on the scanned text and supplied reference and computes character error rate. It is for evaluation only and does not feed the OCR pipeline.

## Remaining work

Run and verify the pretrained BERT experiment on Windows; measure Hindi OCR with Tesseract; inspect the new UI in your browser; verify quality of both sides of the petition research and all source links; check meeting action owners/deadlines and cancellation logic. The interim technical report must be refreshed with final local results before submission. Record the demo and handwritten answers yourself from your own run.
