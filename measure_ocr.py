"""Run on a machine with both Tesseract language data packs installed."""
from evidence import *
from importlib.metadata import version
def edit_distance(a,b):
    prev=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        curr=[i]
        for j,y in enumerate(b,1):
            curr.append(min(prev[j]+1,curr[-1]+1,prev[j-1]+(x!=y)))
        prev=curr
    return prev[-1]
results=[]
for row in rows('references/ocr_ground_truth'):
    actual,method=extract(Path(row['path']).read_bytes(),row['page'],row['language']=='hi',True)
    expected=clean(row['reference_text'])
    errors=edit_distance(expected,actual)
    result=dict(path=row['path'],page=row['page'],method=method,reference_chars=len(expected),errors=errors,CER=errors/len(expected),actual=actual,reference=expected)
    results.append(result)
    print(row['path'],f"CER {result['CER']:.2%}",f"({errors}/{len(expected)} characters)")
Path('ocr_results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf-8')
