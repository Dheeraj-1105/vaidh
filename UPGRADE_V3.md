# Vaidh v3 review and submission preparation

This patch updates code and documentation only. Stop the server; extract the update ZIP into your existing Vaidh folder and replace matching files. Keep data, .venv, rank.joblib, bert_roles, roles_bert.json, the four BERT prediction JSONL files, OCR results and local metrics. Do not retrain on the public evaluation data.

Run these commands in the activated environment on your own laptop:

    python evaluate.py | Tee-Object -FilePath v3_evaluation_run.txt
    python verify.py | Tee-Object -FilePath v3_verification.txt
    python generate_report.py
    python evidence_notes.py | Tee-Object -FilePath practice_notes.txt
    python app.py

The verification output should say Model: roles_bert.json and PASS for action owners, unassigned request, rejected proposal, exact source offsets, live scoped cache and known cross-client upload. The first two commands regenerate the actual live cache benchmark; the report uses your measured OCR CER, retrieval and BERT data. If a command fails, stop and diagnose it before packaging.

In Review: click an action's M05/M07/M09/M12 citation. Check Meera due 10 April, Arjun due 11 April, certificate request unassigned, table update conditional and date not stated. Open the inactive demand-letter proposal and its M11 resolution. M03's earlier proposal is resolved by M04's decision. Expand "All span predictions". The original role labels are preserved; the separate context rules use meeting wording to prevent unsupported assignments. The rules are intentionally conservative on ambiguous new wording.

In Research: submit the same question twice with the same version and matter. The second request shows "reused scoped result". Switching version or client keeps cache keys separate. B cannot see A's private sources, transcript, minutes or evaluation. A renamed known A PDF uploaded to B is also blocked by hash. The local demo is not production access control.

In Evaluation: review both initial and tuned per-class tables, nine claim checks, the OCR CER table, and updated on/off live cache latency/RSS/quality. Open the Technical_Report.pdf and make sure the two pages and actual laptop values are correct.

## Create the final submission ZIP

After checking the UI, stop the server and run:

    python build_submission.py

This creates Vaidh_Submission.zip in the project root. It includes the final BERT checkpoint, tokenization files, both BERT prediction sets, model logs, 60 checked relevance pairs, both reranker configurations, training/evaluation scripts, OCR and search metrics, README and two-page technical report. It excludes the original dataset, credentials, environment, unrelated drafts and the earlier local SVD meeting development artifacts. A reviewer copies the supplied data directory beside app.py or uses setup_data.py with the original ZIP. The trained external model runs locally from the included checkpoint.

Do not submit the update ZIP. Record a 3–4 minute demo following DEMO.md and scan your own handwritten answers into one PDF. The code ZIP, video and handwritten PDF are three separate links.
