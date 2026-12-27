import json, re, hashlib, subprocess, unicodedata, shutil
from pathlib import Path
from functools import lru_cache
import pymupdf as pdf

def rows(name):
    return list(map(json.loads,Path('data/'+name+'.jsonl').read_text(encoding='utf8').splitlines()))

def clean(t):
    return ' '.join(unicodedata.normalize('NFKC',t).split())

def digest(b):
    return hashlib.sha256(b).hexdigest()

samples=json.loads(Path('data/required_inputs.json').read_text(encoding='utf8'))['pdf_processing_samples']
public={Path(x['path']).name:(Path(x['path']),x['pages'][0]) for x in samples}
def files(client):
    if client not in ('a','b'): raise PermissionError()
    return {**public,**{x.name:(x,1) for x in Path('data/matters/matter-'+client).glob('*.pdf')}}

@lru_cache(24)
def extract(blob,page=1,hindi=False,force=False):
    with pdf.open(stream=blob,filetype='pdf') as doc:
        p=doc[page-1]
        t=p.get_text()
        if not hindi and not force and len(t.strip())>40 and '\ufffd' not in t and (not hindi or len(re.findall('[ऀ-ॿ]',t))>80):
            return clean(t),'Native'
        exe=shutil.which('tesseract') or r'C:\Program Files\Tesseract-OCR\tesseract.exe'
        proc=subprocess.run([exe,'stdin','stdout','-l','hin+eng' if hindi else 'eng','--psm','6'],
            input=p.get_pixmap(dpi=270).tobytes('png'),capture_output=True,timeout=60)
        err=proc.stderr.decode(errors='replace')
        if proc.returncode or 'Failed loading language' in err:
            raise ValueError('OCR unavailable. Check language packs. '+err[:250])
        return clean(proc.stdout.decode()),'OCR'

def read(client,name):
    p,n=files(client)[name]
    return extract(p.read_bytes(),n,'_hi' in name)[0]

money=r'INR\s+[\d,]+(?:\.\d+)?'
date=r'\d{1,2} [A-Z][a-z]+ \d{4}'
entities={'Amount':money,'Date':date,'Reference':r'(?:INV|PO|TXN)-[\w-]+','Law':r'(?:Section|Sec\.)\s*\d+\w*','Party':r'[A-Z][a-z]+ (?:Components|Assemblies|Devices|Trading)'}
def payment(t):
    result={'Status':(None,''),'Amount':(None,''),'Payment date':(None,'')}
    for s in re.split(r'(?<=\.)\s+',clean(t)):
        if re.search(r'completed in full|paid in full|fully paid',s,re.I) and not re.search('not|denies',s):
            result['Status']=('Fully paid',s)
        hit=re.search(r'(?:received|paid)\s+(?:only\s+)?('+money+r')|('+money+r') was (?:paid|received)',s,re.I)
        if not hit or re.search(r'\b(?:not|never|denies|if)\b',s,re.I): continue
        result['Amount']=(hit.group(1) or hit.group(2),s)
        if re.search(r'only|partially|remains unpaid',s): result['Status']=('Partially paid',s)
        when=re.search(r'\bon ('+date+')',s)
        if when: result['Payment date']=(when[1],s)
        break
    return result

def petition():
    t=read('a','petition.pdf')
    m=re.search(r'research on whether ([^.]+)',t)
    if m:return 'Does '+m[1].replace(' prevents ',' prevent ')+'?'
    raise ValueError('No explicit research issue located')

def check(claim,e,client):
    path=e.get('source_file')
    if path and path not in [p.as_posix() for p,n in files(client).values()]:
        return 'unsupported','Blocked by matter scope',''
    s=clean(e['exact_text'])
    if path and s not in read(client,Path(path).name):return 'needs review','Citation not located',''
    if not path and re.search(money,claim):return 'unsupported','Public authority cannot verify private payment',s
    if 'court found' in claim.lower() and 'court found' not in s.lower():return 'unsupported','No court finding in passage',s
    if 'does not state' in s or ('agree' in claim and 'disputes' in s):return 'unsupported','Missing or disputed in passage',s
    for pattern in (money,date):
        if set(re.findall(pattern,claim))-set(re.findall(pattern,s)):return 'unsupported','Amount or date absent or different',s
    if ('reply says' in claim and 'response' in str(path) and 'was paid' in s and 'was paid' in claim) or ('petitioner asserts' in claim and 'petitioner says' in s and 'received' in claim and 'received' in s):
        if re.findall(money,claim) and 'not' not in s+claim:return 'supported','Party assertion with matching details',s
    return 'needs review','Unrecognised wording',s

def claims():
    for r in rows('references/claim_checks'):
        pred,why,s=check(r['claim'],r['cited_evidence'],'a')
        expected='supported' if r['reference_status']=='supported_as_party_assertion' else 'unsupported'
        yield [r['claim_id'],r['claim'] if s else 'Restricted',pred,why,s,expected]
