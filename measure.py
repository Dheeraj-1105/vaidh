from evidence import *
expected={
'petition.pdf':{'INR 480,000','INR 80,000','INR 400,000','12 February 2026','15 March 2026','29 March 2026'},
'response_v1.pdf':{'INR 480,000','28 March 2026','29 March 2026'},
'response_v2.pdf':{'INR 480,000','28 March 2026','29 March 2026','30 March 2026'},
'response.pdf':{'INR 480,000','INR 160,000','7 April 2026'},
'private_note.pdf':{'INR 480,000','INR 160,000','INR 320,000','INR 210,000','7 April 2026'}}
tp=fp=fn=0
log={}
for name,truth in expected.items():
    t=read('b' if name in ('response.pdf','private_note.pdf') else 'a',name)
    found=set(re.findall(money,t)+re.findall(date,t))
    tp+=len(found&truth)
    fp+=len(found-truth)
    fn+=len(truth-found)
    log[name]=dict(expected=sorted(truth),found=sorted(found))
log['score']=dict(tp=tp,fp=fp,fn=fn,precision=tp/(tp+fp),recall=tp/(tp+fn),F1=2*tp/(2*tp+fp+fn))
print(log['score'])
Path('entities.json').write_text(json.dumps(log,indent=2))
