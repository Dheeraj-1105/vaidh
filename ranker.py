from evidence import rows,clean
import re,json,joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Anchor, question and reviewed scope of each source excerpt, in reading order.
cases={
'sc-14016f7bd976de2b':[
('The High Court after','What record did the High Court direct the Collector to examine?','Direction to inspect the Assistant Collector proceedings'),
('Since an alternate','Why did the High Court decline interference in the writ petition?','Alternate remedy rationale'),
('Section 35B of the Act provides','Which orders cannot be appealed to CEGAT under Section 35B?','CEGAT jurisdiction over Section 35E orders'),
('Therefore, we set','Which writ petition number was restored for fresh consideration?','Remand and restoration of the writ')],
'sc-358df3d6a9c07d49':[
('The respondent herein filed','What post was the respondent selected for before lesser merit candidates were appointed?','Initial recruitment allegation'),
('The State went','What happened to the State’s second appeal and SLP against the decree?','Procedural outcomes of State challenges'),
('The First Appellant Court','Which benefits did the first appellate court declare in addition to seniority?','Intermediate award of monetary benefits and service length'),
('In the result, we allow','What effective date was substituted in the final order for salary and allowances?','Final modification of effective date')],
'sc-841115f3402044c3':[
("Appellant's application",'Which revisional application number was dismissed by the High Court?','Revisional proceeding and identifier'),
('The appellant by filing','Under which CPC section did the appellant seek enhanced rent?','Statutory basis of the application'),
('Shri Vijay Hansaria','Did the appellant’s counsel object to the suggestion of the respondent?','Counsel response to proposal'),
('Accordingly, we dispose','When would rent for the two premises commence under the disposal order?','Rent direction and commencement')],
'sc-a9e3f6921f99decc':[
('This appeal under','Under which provision of the Consumer Protection Act was the appeal filed?','Statutory appeal provision'),
('The Commission has noted','When was the last claim made on the Bank according to the Commission?','Bank demand and complaint chronology'),
('It is pleaded','How long did the appellant say he remained in custody before bail?','Plea describing detention period'),
('As a matter of fact','What evidence explaining the delay after release was requested but never filed?','Missing affidavit after release')],
'sc-d0bcfb03eca67a4a':[
('The Labour Commissioner,','How many workers were covered by the original deemed permission for retrenchment?','Original workforce and permission'),
('This order was challenged','Which writ petition number did the workers use to challenge the order?','Workers’ writ identifier'),
('During the pendency','What did the revised Labour Commissioner order decide about permission?','Revised refusal during appeal'),
('However, we make','Which deemed permission question could the appellant no longer reagitate?','Bar on reopening the statutory question')]}
def examples():
    docs={d['document_id']:d for d in rows('clean_corpus/documents')}
    splits={d['document_id']:d for d in rows('clean_corpus/splits')}
    refs=[p for r in rows('evaluation/retrieval_reference_passages') for p in r['relevant_passages']]
    forbidden={docs[p['document_id']]['case_family_id'] for p in refs}
    assert len({splits[k]['case_family_id'] for k in cases})==5
    for n,(k,items) in enumerate(cases.items()):
        fam=splits[k]['case_family_id']
        assert splits[k]['split']=='train' and fam not in forbidden
        t=docs[k]['text']
        at=[re.search(r'\s+'.join(map(re.escape,x[0].split())),t).start() for x in items]+[len(t)]
        assert at==sorted(at)
        for j,(_,q,topic) in enumerate(items):
            for z in sorted([j,(j+1)%4,(j+2)%4]):
                a,b=at[z:z+2]
                passage=t[a:b]
                assert all(clean(p['exact_text']) not in clean(t) for p in refs)
                yield dict(question_id=f'T{n*4+j+1:02}',question=q,document_id=k,family=fam,validation=n>=3,
                    start=a,end=b,passage=passage,label=int(z==j),reason=('Addresses '+topic if z==j else 'Discusses '+items[z][2]+' rather than '+topic))
def tokens(s):
    return [x for x in re.findall(r"\w+",s.lower()) if x not in ENGLISH_STOP_WORDS]

def features(q,t):
    a,b=tokens(q),tokens(t)
    qa=set(a)
    def coverage(seq):
        return len(qa&set(seq))/max(1,len(qa))
    # Short local evidence windows limit the advantage long passages obtain
    # from scattered incidental matches.
    windows=[b[i:i+45] for i in range(0,max(1,len(b)),20)]
    ab=set(zip(a,a[1:]))
    def phrase(w):
        return len(ab&set(zip(w,w[1:])))/max(1,len(ab))
    return [coverage(b),max(map(coverage,windows)),coverage(b)*len(qa)/max(1,len(b))**.5,
            max(map(phrase,windows))]

def combined_scores(model,features_matrix):
    # Both variants have the same fixed blend with original candidate order.
    # The conservative prior is a standard reciprocal-rank weight, independent
    # of public reference labels.
    probs=model.predict_proba(features_matrix)[:,1]
    prior=1/(1+np.arange(len(probs))/5)
    return .65*probs+.35*prior

def train_rank():
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    data=list(examples())
    with open('pairs.jsonl','w',encoding='utf8') as f:
        for r in data:print(json.dumps(r),file=f)
    X=np.array([features(r['question'],r['passage']) for r in data])
    y=np.array([r['label'] for r in data])
    fit=np.array([not r['validation'] for r in data])
    models={}
    log={}
    for run,size in [(1,3),(2,4)]:
        scores=[]
        for c in [.1,1,10]:
            model=make_pipeline(StandardScaler(),LogisticRegression(C=c,random_state=42)).fit(X[fit,:size],y[fit])
            # Validation uses identical candidate ordering for both runs:
            # whole-passage token coverage, followed by source order.
            ranks=[]
            for p,l in zip(X[~fit].reshape(-1,3,4),y[~fit].reshape(-1,3)):
                order=np.argsort(-p[:,0],kind='stable')
                values=combined_scores(model,p[order,:size])
                labels=l[order][np.argsort(-values,kind='stable')]
                ranks.append(1+int(np.argmax(labels)))
            scores.append(float(np.mean(1/np.array(ranks))))
        c=[.1,1,10][np.argmax(scores)]
        models[run]=make_pipeline(StandardScaler(),LogisticRegression(C=c,random_state=42)).fit(X[:,:size],y)
        log[run]=dict(validation=scores,C=c,features=size,weights=models[run][-1].coef_.tolist())
    best=max(models,key=lambda s:max(log[s]['validation']))
    joblib.dump((best,models),'rank.joblib')
    open('training.json','w').write(json.dumps(dict(preferred=best,runs=log,blend={'model':.65,'rank_prior':.35},validation_questions=8,fit_questions=12,final_pairs=60),indent=2))
    print(log,best)
if __name__=='__main__':train_rank()
