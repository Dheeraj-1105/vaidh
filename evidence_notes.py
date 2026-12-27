"""Print factual evidence to help the candidate prepare their own handwritten notes."""
import json
from pathlib import Path
import re
from evidence import rows,digest,read,payment,clean

r=json.loads(Path('results.json').read_text(encoding='utf8'))
ocr=json.loads(Path('ocr_results.json').read_text(encoding='utf8'))
roles=json.loads(Path('roles_bert.json').read_text(encoding='utf8'))
print('1. OCR source and extraction: evidence.extract; ocr_results.json')
for scan in ocr:
    print(scan['path'],scan['page'],f"CER={scan['CER']:.2%}")
    print('Reference:',scan['reference'][:220])
    print('Extracted:',scan['actual'][:220])
print('\n2. Duplicate hashes: evidence.digest; original citation: response_v1.pdf page 1')
for n in ('statute_contract_source_hi.pdf','statute_contract_source_hi_duplicate.pdf'):
    print(n,digest((Path('data/raw_pdfs')/n).read_bytes()))
print('Original payment sentence:',payment(read('a','response_v1.pdf'))['Amount'][1])
print('\n3. First document IDs for Q01 from results.json')
for method in ('Sparse','Dense','Hybrid'):
    print(method,r['search'][method]['results']['Q01']['order'][0],r['coverage'])
print('\n4. Graph on/off: search.Library.rank and results.json')
for method in ('Graph off','Graph on'):
    print(method,r['search'][method]['mean'])
print('Q09 path:',r['search']['Graph on']['results']['Q09']['paths'])
print('\n5. Choose and inspect a checked hard-negative: ranker.examples and pairs.jsonl')
for i,row in enumerate(map(json.loads,Path('pairs.jsonl').read_text(encoding='utf8').splitlines()),1):
    if row['label']==0:
        print('Row',i,row['question_id'],row['document_id'],row['start'],row['end'])
        print('Question:',row['question'],'Reason:',row['reason'],'Passage:',row['passage'])
        break
print('\n6. Ablation: ranker.features; same question, same candidate pool')
for method in ('Rank1','Rank2'):
    v=r['search'][method]['results']['Q01']
    print(method,r['search'][method]['mean'])
    print('Q01 ranked IDs:',[(i+1,p[0]) for i,p in enumerate(v['order'])])
print('\n7. C03/C04: evidence.check and results.json checks')
for row in r['checks']:
    if row[0] in ('C03','C04'):print(row)
print('Petition receipt date stored as:',repr(payment(read('a','petition.pdf'))['Payment date'][0]))
print('\n8. Model and contextual correction: train_pretrained.py, minute_review.build_minutes')
print('Epoch',roles['selected'],'initial/tuned public macro F1:',roles['public_eval']['initial']['macro avg']['f1-score'],roles['public_eval']['tuned']['macro avg']['f1-score'])
for row in map(json.loads,Path('bert_public_eval_tuned.jsonl').read_text(encoding='utf8').splitlines()):
    if row[0]=='matter-a-meeting' and row[1] in ('S033','S034','S035','S036','S040','S043','S044'):print(row)
print('\n9. Version and isolation: evidence.files / app.upload / meetings.minutes')
print('Corrected:',payment(read('a','response_v2.pdf'))['Payment date'])
print('Original:',payment(read('a','response_v1.pdf'))['Payment date'])
print('B:',payment(read('b','response.pdf')))
print('\n10. Scoped cache: search.Library.cached_rank / evaluate.run / results.json')
print(json.dumps(r['benchmark'],indent=2))
