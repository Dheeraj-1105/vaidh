from search import *
import json,time,psutil,platform,os,statistics
from pathlib import Path
from evidence import claims

def run(lib):
    qs=questions()
    refs={r['query_id']:r['relevant_passages'] for r in rows('evaluation/retrieval_reference_passages')}
    out={}
    Path('graph.json').write_text(json.dumps({k:lib.docs[k]['text'][a:b] for k,(a,b) in lib.edges.items()},indent=2))
    for mode in ['Sparse','Dense','Hybrid','Rank1','Rank2','Graph off','Graph on']:
        scores=[]
        predictions={}
        for q in qs:
            key=q['query_id']
            if mode.startswith('Graph') and key not in ('Q01','Q03','Q09'):continue
            rank,paths=lib.rank(q,mode,mode=='Graph on')
            scores.append(score(lib,rank,refs[key]))
            predictions[key]=dict(question=q['question'],metrics=scores[-1],order=[lib.parts[i] for i in rank],paths=paths)
            if mode.startswith('Rank'):
                pool=lib.rank(q,'Hybrid')[0]
                values=dict(zip(pool,lib.rerank_values(q,pool,int(mode[-1]))))
                predictions[key]['candidate_pool']=[lib.parts[i] for i in pool]
                predictions[key]['rerank_scores']=[float(values[i]) for i in rank]
        out[mode]=dict(mean=np.mean(scores,axis=0).tolist(),results=predictions)
        print(mode,out[mode]['mean'])
    timings=[]
    for cache in [False,True]:
        lib.clear_rank_cache()
        samples=[]
        hits=0
        for _ in range(3):
            for q in qs:
                start=time.perf_counter()
                if cache:
                    result,_,hit=lib.cached_rank(q,'a','v1')
                    hits+=hit
                else:result=lib.rank(q)[0]
                samples.append((time.perf_counter()-start)*1000)
                assert [list(lib.parts[i]) for i in result]==[list(x) for x in out['Hybrid']['results'][q['query_id']]['order']]
        timings.append(dict(cache=cache,ms_per_query=statistics.mean(samples),median_ms=statistics.median(samples),
                            rss_MB=psutil.Process().memory_info().rss/1e6,requests=len(samples),hits=hits,
                            recall_at_5=out['Hybrid']['mean'][0],mrr_at_5=out['Hybrid']['mean'][1]))
    lib.clear_rank_cache()
    print('Live cache benchmark:',timings)
    result=dict(coverage=lib.coverage,search=out,benchmark=timings,hardware=dict(system=platform.system(),
        processor=platform.processor(),logical_cpus=os.cpu_count(),ram_GB=round(psutil.virtual_memory().total/1e9,2),
        python=platform.python_version()),checks=[(r[0],r[2],r[-1]) for r in claims()])
    tmp=Path('results.tmp')
    tmp.write_text(json.dumps(result,indent=2),encoding='utf8')
    tmp.replace('results.json')
if __name__=='__main__':run(Library())
