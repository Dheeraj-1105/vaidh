"""Assemble the code ZIP without data duplication, secrets or installed environments."""
import hashlib
from importlib.metadata import version,PackageNotFoundError
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import json
import sys
import platform
from generate_report import build_report

root=Path(__file__).resolve().parent
required=[
    'app.py','evidence.py','search.py','ranker.py','meetings.py','minute_review.py','minute_check.py',
    'train_pretrained.py','evaluate.py','measure.py','measure_ocr.py','generate_report.py','build_submission.py',
    'verify.py','setup_data.py','smoke.py','style.css','requirements.txt','requirements-pretrained.txt',
    'README.md','UPGRADE_V3.md','DEMO.md','start.bat','rank.joblib','pairs.jsonl','training.json',
    'entities.json','ocr_results.json','results.json','graph.json','baseline/results.json','roles_bert.json',
    'bert_dev_initial.jsonl','bert_dev_tuned.jsonl','bert_public_eval_initial.jsonl','bert_public_eval_tuned.jsonl',
    'bert_roles/model.safetensors','bert_roles/config.json','bert_roles/tokenizer_config.json',
    'bert_roles/vocab.txt','v3_verification.txt'
]
missing=[name for name in required if not (root/name).is_file()]
if missing:sys.exit('Cannot package yet. Missing: '+', '.join(missing))
role=json.loads((root/'roles_bert.json').read_text(encoding='utf8'))
assert role['public_count']==337 and role['train_count']>0
assert len((root/'bert_public_eval_tuned.jsonl').read_text().splitlines())==337
assert len((root/'pairs.jsonl').read_text().splitlines())>=60
raw_log=(root/'v3_verification.txt').read_bytes()
log=raw_log.decode('utf-16' if raw_log.startswith((b'\xff\xfe',b'\xfe\xff')) else 'utf-8-sig',errors='replace')
for required_pass in ['PASS live cache isolated by client and version','PASS exact minute source offsets','PASS known cross-client upload blocked','PASS action ownership, dates, revised decision and rejected proposal','Model: roles_bert.json']:
    if required_pass not in log:sys.exit('Run verify.py with trained BERT and save the full output to v3_verification.txt. Missing: '+required_pass)
build_report()
versions={'python':platform.python_version(),'platform':platform.platform(),'packages':{}}
for name in ('torch','transformers','safetensors','numpy','scipy','scikit-learn','joblib','threadpoolctl','PyMuPDF','starlette','uvicorn','python-multipart','psutil','httpx'):
    try:versions['packages'][name]=version(name)
    except PackageNotFoundError:versions['packages'][name]='not installed'
(root/'environment_versions.json').write_text(json.dumps(versions,indent=2),encoding='utf8')
required+=['Technical_Report.pdf','environment_versions.json']
for extra in ('bert_roles/tokenizer.json','bert_roles/special_tokens_map.json','v3_evaluation_run.txt','training_run.txt','evidence_notes.py','practice_notes.txt','requirements-pretrained.txt'):
    if (root/extra).is_file() and extra not in required:required.append(extra)
out=root/'Vaidh_Submission.zip'
manifest={}
with ZipFile(out,'w',compression=ZIP_DEFLATED,compresslevel=6) as z:
    for name in required:
        p=root/name
        content=p.read_bytes()
        manifest[name]={'bytes':len(content),'sha256':hashlib.sha256(content).hexdigest()}
        z.writestr(name,content)
    z.writestr('artifact_manifest.json',json.dumps(manifest,indent=2))
with ZipFile(out) as z:
    if z.testzip():raise ValueError('ZIP integrity check failed')
    assert '.venv' not in ' '.join(z.namelist())
print('Created',out.name,f'({out.stat().st_size/1e6:.1f} MB)',len(manifest),'files plus manifest')
print('The original student pack and installed environment are intentionally excluded. Submit the video and handwritten PDF separately.')
