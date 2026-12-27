# Practice run | aim for 3 minutes 40 seconds

- 0:00–0:35. Introduce Vaidh as local evidence review. Open Files, inspect the English scan and click an amount. Confirm the word NOT. Upload the Hindi duplicate and show the shared identity. Check both Hindi pages before recording.
- 0:35–1:10. Show the petition and original reply side by side. Open the amount links. Explain why the receipt date stays missing. Use the correction, reopen the old citation and point to the newer-copy notice.
- 1:10–1:55. Read the petition in Research and inspect the question. Show a linked paragraph and discuss any insufficient evidence. Run Q09 without and with Graph. Open the statute. Contrast a court-filtered Q01.
- 1:55–2:30. Show Evaluation and compare Hybrid, Rank1 and Rank2. Describe the family split, the validation tie and the rerank recall loss. Show C03 and C04 with the same claim.
- 2:30–3:10. Review predicted roles and follow a meeting source. Explain BERT fine-tuning with dev checkpoint selection. Show the initial/tuned macro-F1, the M09 prediction error corrected by explicit context, action owners and rejected M10 demand-letter proposal.
- 3:10–3:40. Switch to B and show its invoice details and absence of A's minutes. Simulate an unreadable PDF. Explain measured repeat-query speed, RAM and limitations. Mention any incomplete features clearly.

## Page 12 evidence locations

Write the answers yourself after checking your own run. Each needs a code location and concrete evidence in 2–4 handwritten lines.

1. evidence.extract and the English synthetic scan, page 1.
2. evidence.digest, Files duplicate notice and Review original citation.
3. search.Library.rank and results.json, Q01 order index zero for each method.
4. search.Library.rank, graph.json and results.json Graph on/off paths.
5. ranker.examples and pairs.jsonl row 2. Read the source passage and reconsider the label.
6. ranker.features and results.json Rank1/Rank2; count ranks starting at one.
7. evidence.check and evidence.payment, C03/C04 in Evaluation.
8. train_pretrained.main and minute_review.build_minutes, roles_bert.json and bert_public_eval_tuned.jsonl. Inspect M09–M11 in context.
9. evidence.files, meetings.minutes and verification.txt. Repeat the switch before recording.
10. evaluate.run and results.json benchmark. Use the numbers from the run you describe.
