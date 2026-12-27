import json,joblib,numpy as np
from pathlib import Path
from scipy.sparse import hstack
from scipy.special import softmax
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from threadpoolctl import threadpool_limits
from evidence import rows,digest

labels=[x['name'] for x in json.loads(Path('data/meetings/label_schema.json').read_text())['labels']]
def data(split,client_only=False):
    for m in rows('meetings/'+split):
        if client_only and Path(m['source_file']).name!='client_a_meeting.txt':continue
        raw=Path(m['source_file']).read_bytes()
        assert digest(raw)==m['source_sha256']
        t=raw.decode()
        spans=m['spans']
        for j,s in enumerate(spans):
            a,b=s['offset_start'],s['offset_end']
            assert t[a:b]==s['text']
            yield (m['meeting_id'],s,(s['text'],t[max(0,a-135):a],t[b:b+135]))
def matrix(v,items):
    return hstack([v.transform(z)*w for z,w in zip(zip(*(r[2] for r in items)),[1,.28,.28])],format='csr')
def truth(items):
    return np.array([labels.index(r[1]['label']) for r in items])
def predict(x,w,h):
    return (np.tanh(x@w)@h).argmax(1)
def report(r,p):
    return classification_report(truth(r),p,labels=range(len(labels)),target_names=labels,zero_division=0,output_dict=True)
def train():
    trainset=list(data('train'))
    dev=list(data('dev'))
    vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=6000,sublinear_tf=True,dtype=np.float32)
    vec.fit(r[2][0] for r in trainset)
    x=matrix(vec,trainset)
    dx=matrix(vec,dev)
    y=truth(trainset)
    # Unsupervised low-rank reconstruction pretraining, using only train transcripts.
    w=TruncatedSVD(64,random_state=42).fit(x).components_.T.copy()
    rng=np.random.default_rng(42)
    h=rng.normal(0,.12,(64,12)).astype('f')
    initial=w.copy(),h.copy()
    history=[]
    best=-1
    for epoch in range(1,26):
        loss=0
        for idx in np.array_split(rng.permutation(len(y)),24):
            batch=x[idx]
            a=np.tanh(batch@w)
            p=softmax(a@h,axis=1)
            loss-=np.log(p[np.arange(len(idx)),y[idx]]+1e-9).sum()
            p[np.arange(len(idx)),y[idx]]-=1
            delta=p/len(idx)
            w-=1.6*(batch.T@((delta@h.T)*(1-a*a)))
            h-=1.6*a.T@delta
        f=report(dev,predict(dx,w,h))['macro avg']['f1-score']
        history.append([epoch,float(loss/len(y)),f])
        if f>best:
            best=f
            chosen=w.copy(),h.copy()
            selected=epoch
    joblib.dump((vec,*chosen),'roles.joblib',compress=3)
    results=dict(history=history,selected=selected)
    for split,items in [('dev',dev),('public_eval',list(data('public_eval')))]:
        xx=matrix(vec,items)
        results[split]={}
        for stage,model in [('initial',initial),('tuned',chosen)]:
            pred=predict(xx,*model)
            results[split][stage]=report(items,pred)
            print(split,stage,len(items),results[split][stage]['macro avg']['f1-score'])
            with open(split+'_'+stage+'.jsonl','w') as out:
                for (mid,s,_),p in zip(items,pred):
                    print(json.dumps([mid,s['span_id'],s['label'],labels[p]]),file=out)
    Path('roles.json').write_text(json.dumps(results,indent=2))

def role_metrics_path():
    if Path('roles_bert.json').is_file() and Path('bert_roles/model.safetensors').is_file():
        return Path('roles_bert.json')
    return Path('roles.json')

def minutes(client):
    if client!='a':raise PermissionError()
    items=list(data('public_eval',True))
    if role_metrics_path().name=='roles_bert.json':
        from train_pretrained import predict_items
        prediction=predict_items(items)
    else:
        v,w,h=joblib.load('roles.joblib')
        prediction=predict(matrix(v,items),w,h)
    for (_,s,_),p in zip(items,prediction):
        yield s,labels[p]

if __name__=='__main__':
    with threadpool_limits(2):train()
