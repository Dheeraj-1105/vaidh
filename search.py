from evidence import rows,petition,clean
import re, json, numpy as np
from collections import OrderedDict
from threading import RLock
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

class Library:
    def __init__(self):
        self.docs={d['document_id']:d for d in rows('clean_corpus/documents')}
        self._rank_cache=OrderedDict()
        self._cache_lock=RLock()
        self.parts=[]
        self.edges={}
        for k,d in self.docs.items():
            t=d['text']
            words=list(re.finditer(r'\S+',t))
            for i in range(0,len(words),115):
                self.parts.append((k,words[i].start(),words[min(i+199,len(words)-1)].end()))
                if i+200>=len(words):break
            if k.startswith('sc-'):
                m=re.search(r'(?:section|s\.)\s*74 of the (?:Indian )?Contract Act|\b(?:Indian )?Contract Act\b',t,re.I)
                if m:self.edges[k]=(max(0,m.start()-110),m.end()+130)
        self.coverage=(len(self.docs),sum(len(d['text'].split()) for d in self.docs.values()))
        self.vec=TfidfVectorizer(stop_words='english',sublinear_tf=True,dtype=np.float32)
        self.X=self.vec.fit_transform(self.text(i) for i in range(len(self.parts)))
        counts=CountVectorizer(vocabulary=self.vec.vocabulary_,stop_words='english').transform(self.text(i) for i in range(len(self.parts))).astype(np.float32).tocsr()
        lengths=np.asarray(counts.sum(axis=1)).ravel()
        df=np.asarray((counts>0).sum(axis=0)).ravel()
        self.bm_idf=np.log1p((len(lengths)-df+.5)/(df+.5))
        # BM25, k1=1.2 and b=.75; normalise each passage length.
        norm=1.2*(.25+.75*lengths/max(lengths.mean(),1))
        counts.data=counts.data*2.2/(counts.data+np.repeat(norm,np.diff(counts.indptr)))
        self.B=counts
        self.svd=TruncatedSVD(128,random_state=17)
        with threadpool_limits(2):
            self.D=normalize(self.svd.fit_transform(self.X))
        import joblib
        self.preferred,self.models=joblib.load('rank.joblib')
        self.ids=np.array([k for k,a,b in self.parts])

    def text(self,i):
        k,a,b=self.parts[i]
        return self.docs[k]['text'][a:b]

    def rank(self,q,mode='Hybrid',graph=False):
        def allowed(d):
            return all(not q.get(f) or q[f]==d[f] for f in ('court','document_type')) and (
                not q.get('decision_date_to') or bool(d['decision_date'] and d['decision_date']<=q['decision_date_to']))
        valid={k for k,d in self.docs.items() if allowed(d)}
        cand=np.flatnonzero(np.isin(self.ids,list(valid)))
        x=self.vec.transform([q['question']])
        if not x.nnz:return [],[]
        with threadpool_limits(1):
            sparse=np.asarray(self.B[:,x.indices]@self.bm_idf[x.indices]).ravel()
            dense=self.D@normalize(self.svd.transform(x))[0]
        def order(v):
            return [int(i) for i in cand[np.argsort(-v[cand],kind='stable')] if v[i]>0]
        a,b=order(sparse),order(dense)
        if mode=='Sparse':return a[:20],[]
        if mode=='Dense':return b[:20],[]
        scores={}
        for ranking in (a,b):
            for j,i in enumerate(ranking[:200]):scores[i]=scores.get(i,0)+1/(30+j)
        base=sorted(scores,key=scores.get,reverse=True)
        # Prefer non-redundant evidence before backfilling: at most two
        # passages from a case family in the first five whenever possible.
        diversified=[]
        deferred=[]
        families={}
        for i in base:
            k,l,h=self.parts[i]
            family=self.docs[k]['case_family_id']
            overlaps=any(k==self.parts[j][0] and min(h,self.parts[j][2])-max(l,self.parts[j][1]) >= .35*min(h-l,self.parts[j][2]-self.parts[j][1]) for j in diversified)
            if len(diversified)<5 and families.get(family,0)<2 and not overlaps:
                diversified.append(i)
                families[family]=families.get(family,0)+1
            else:deferred.append(i)
        base=diversified+deferred
        if mode.startswith('Rank') and base:
            size=int(mode[-1])
            pool=base[:20]
            values=self.rerank_values(q,pool,size)
            return [pool[j] for j in np.argsort(-values,kind='stable')],[]
        paths=[]
        act='statute-contract-extract'
        if graph:
            if act in valid and any(self.parts[i][0]==act for i in base[:5]):
                t=self.docs[act]['text']
                for section in re.findall(r'(?i)section +([0-9]+)',q['question']):
                    m=re.search(r'\b'+section+r'\.\s*Compensation',t)
                    if m:
                        extra=next((i for i,(k,l,h) in enumerate(self.parts) if k==act and l<=m.start() and h>=m.end()+400),None)
                        if extra is not None:
                            paths.append((act,m.start(),m.start()+550,'Contract Act → section '+section+' → operative text'))
                            base=[extra]+[j for j in base if j!=extra]
                            return base[:20],paths
            for i in base[:5]:
                k=self.parts[i][0]
                if k not in self.edges:continue
                lo,hi=self.edges[k]
                if act not in valid:
                    paths.append((k,lo,hi,'Statute excluded by filters'))
                    break
                extra=next((j for j in a if self.parts[j][0]==act),None)
                if extra is not None:
                    paths.append((k,lo,hi,'Act mention → '+act))
                    base=[extra]+[j for j in base if j!=extra]
                    break
        return base[:20],paths

    def clear_rank_cache(self):
        with self._cache_lock:
            self._rank_cache.clear()

    def cached_rank(self,q,client,version,mode='Hybrid',graph=False):
        """Bounded per-process memoization, keyed by matter and file version.
        Only shared-corpus rank indices and paths are stored, with private
        query keys isolated by client. Rebuilding Library clears the cache.
        """
        if client not in ('a','b') or version not in ('v1','v2'):raise PermissionError
        key=(client,version,mode,bool(graph),json.dumps(q,sort_keys=True,ensure_ascii=False))
        with self._cache_lock:
            if key in self._rank_cache:
                order,paths=self._rank_cache.pop(key)
                self._rank_cache[key]=(order,paths)
                return list(order),list(paths),True
        order,paths=self.rank(q,mode,graph)
        with self._cache_lock:
            self._rank_cache[key]=(tuple(order),tuple(tuple(path) for path in paths))
            while len(self._rank_cache)>128:self._rank_cache.popitem(last=False)
        return order,paths,False

    def rerank_values(self,q,pool,size):
        from ranker import features,combined_scores
        if not pool:return np.array([])
        return combined_scores(self.models[size],np.array([features(q['question'],self.text(i)) for i in pool])[:,:size+2])

    def answer(self,q,rank):
        """Select complete, distinct source sentences with exact offsets.
        Read up to 20 retrieved passages; diversity is used only for answer
        evidence, not to change the frozen ranking or its metrics.
        """
        from ranker import tokens
        terms=set(tokens(q['question']))
        pool={}
        for pos,i in enumerate(rank):
            k,a,b=self.parts[i]
            raw=self.docs[k]['text'][a:b]
            boundaries=[0]
            for m in re.finditer(r'[.!?]\s+(?=[A-Z“"(])',raw):
                previous=raw[max(0,m.start()-16):m.start()+1]
                if re.search(r'(?i)\b(?:mr|mrs|ms|dr|no|nos|sec|art|shri|vs|v|rs|etc|[A-Z])\.$',previous):
                    continue
                boundaries.append(m.end())
            boundaries.append(len(raw))
            for lo,hi in zip(boundaries,boundaries[1:]):
                segment=raw[lo:hi]
                l=a+lo+len(segment)-len(segment.lstrip())
                h=a+hi-len(segment)+len(segment.rstrip())
                s=clean(self.docs[k]['text'][l:h])
                if not s.endswith(('.', '!', '?')):continue
                words=set(tokens(s))
                overlap=len(terms&words)
                if (l==a or not 40<=len(s)<=900 or len(words)<8 or
                    overlap<max(2,len(terms)*.20) or not re.match(r'[A-Z“"\(]',s)):continue
                # Prefer a source's legal reasoning to procedural correspondence.
                authority=bool(re.search(r'\b(?:this court held|court(?:s)? (?:will|may|cannot|must|held|found)|it was held|is entitled|is not barred|would not be an absolute bar)\b',s,re.I))
                relevance=overlap/max(1,len(terms))+.12/(1+pos/5)+.15*authority
                if (k,l,h) not in pool or relevance>pool[k,l,h][0]:
                    pool[k,l,h]=(relevance,s,i,words)
        chosen=[]
        used=set()
        while pool and len(chosen)<4:
            def merit(key):
                v,s,i,w=pool[key]
                similarity=max((len(w&x[4])/max(1,min(len(w),len(x[4]))) for x in chosen),default=0)
                if similarity>=.82:return -1
                family=self.docs[key[0]]['case_family_id']
                return v-.32*similarity-.16*(family in used)
            key=max(pool,key=merit)
            if len(chosen)==3:
                # Reserve one distinct, relevant condition/constraint when
                # present. Do not infer legal polarity from a keyword alone.
                limitation=re.compile(r'\b(?:unless|except|provided that|subject to|only if|no (?:arbitrable )?dispute|court(?:s)? will not|cannot be referred)\b',re.I)
                if not any(limitation.search(x[1]) for x in chosen):
                    qualifiers=[k for k in pool if merit(k)>=0 and limitation.search(pool[k][1])]
                    if qualifiers:key=max(qualifiers,key=merit)
            if merit(key)<0:break
            v,s,i,w=pool.pop(key)
            chosen.append((key,s,i,v,w))
            used.add(self.docs[key[0]]['case_family_id'])
        return [(s,i,k,a,b) for (k,a,b),s,i,_,_ in chosen]

def questions():
    qs=rows('evaluation/retrieval_queries')
    qs[-1]['question']=petition()
    return qs

def score(lib,rank,refs):
    hits=[]
    for ref in refs:
        for j,i in enumerate(rank[:5],1):
            k,a,b=lib.parts[i]
            l,h=ref['offset_start'],ref['offset_end']
            if k==ref['document_id'] and lib.docs[k]['text_sha256']==ref['text_sha256'] and min(b,h)-max(a,l)>=(h-l)*.5:
                hits.append(j)
                break
    return len(hits)/len(refs),1/min(hits) if hits else 0
