from starlette.applications import Starlette
from starlette.responses import HTMLResponse,Response,RedirectResponse
from starlette.routing import Route
from html import escape as esc
from urllib.parse import urlencode
from evidence import *
from search import Library,questions
from meetings import minutes,role_metrics_path
from minute_review import build_minutes
import uvicorn,secrets
lib=Library()
states={}
metrics=json.loads(Path('results.json').read_text())
def link(label,**params):
    return '<a href="/?'+esc(urlencode(params))+'">'+esc(str(label))+'</a>'
def table(head,rows):
    return '<div class=table-scroll><table><tr>'+''.join('<th>'+esc(h)+'</th>' for h in head)+'</tr>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</table></div>'
def metric_cards(items):
    return '<div class="metrics">'+''.join('<section class="metric"><small>'+esc(label)+'</small><b>'+esc(str(value))+'</b><span>'+esc(detail)+'</span></section>' for label,value,detail in items)+'</div>'
def panel(title,body):
    return '<details><summary>'+esc(title)+'</summary>'+body+'</details>'
def src(name,label=None,s=''):
    return link(label or name,tab='Files',doc=name,quote=s)
def review(c,v):
    names=['petition.pdf','response_'+v+'.pdf'] if c=='a' else ['private_note.pdf','response.pdf']
    records=[payment(read(c,n)) for n in names]
    out='<h1>Payment review</h1><p>Statements by the parties · Verify against independent records.</p>'
    if c=='a':
        out+='<nav>Current reply · '+v+' '+link('Use original',version='v1')+link('Use correction',version='v2')+'</nav>'
    out+=table(['Invoice evidence']+names,[[f]+[src(n,val,s) if val else 'Missing' for n,r in zip(names,records) for val,s in [r[f]]] for f in records[0]])
    for f in records[0]:
        if len({r[f][0] for r in records if r[f][0]})>1:out+='<strong>Disagreement · '+f+'</strong> '
    if c=='b':return out+'<p>Only Client B documents are available here.</p>'
    out+='<p>'+src('response_v1.pdf','Open original citation',payment(read(c,'response_v1.pdf'))['Amount'][1])+'</p>'
    out+='<h2>Meeting minutes</h2><p>'+('Pretrained BERT · ' if role_metrics_path().name=='roles_bert.json' else 'Local baseline · ')+'Draft from predicted roles · Select a turn to inspect the transcript.</p>'
    items=list(minutes(c))
    raw=Path('data/meetings/client_a_meeting.txt').read_text(encoding='utf8')
    structured=build_minutes(items,raw)
    def cite(e):
        return link(e.turn,tab='Transcript',start=e.start,end=e.end)
    def line(e):
        return cite(e)+' <span class="speaker">'+esc(e.speaker)+'</span> '+esc(e.quote)+' <small>Predicted: '+esc(', '.join(e.roles))+'</small>'
    def action_rows(actions):
        for a in actions:
            extra=''
            for n in a.notes:
                extra+='<div class="metadata">'+cite(n)+' '+esc(n.quote)+'</div>'
            if a.resolution:
                extra+='<div class="resolution">Later context · '+cite(a.resolution)+' '+esc(a.resolution.quote)+'</div>'
            yield [esc(a.evidence.quote)+' '+cite(a.evidence)+extra,esc(a.owner),esc(a.due),
                   '<span class="status '+('active-task' if a.status=='Pending' else '')+'">'+esc(a.status)+'</span>',
                   esc(', '.join(a.evidence.roles))]
    pending=[a for a in structured['actions'] if a.status not in ('Not authorised / cancelled','Needs review')]
    other=[a for a in structured['actions'] if a not in pending]+structured['proposals']
    out+=metric_cards([('Pending or conditional',len(pending),'Includes unassigned work'),('Decisions',len(structured['decisions']),'Source-linked transcript context'),('Proposals / inactive',len(other),'Review before acting')])
    out+='<h3>Action register</h3><p class="muted">Owners and dates are taken only from explicit commitments. "Not stated" fields require confirmation. The source wording remains authoritative.</p>'
    out+='<div class="action-table">'+table(['Task and source','Owner','Due date','Status','Model role'],action_rows(pending))+'</div>'
    if other:out+='<h3>Proposals and inactive work</h3><div class="action-table">'+table(['Proposal and source','Owner','Due date','Status','Model role'],action_rows(other))+'</div>'
    names={'decisions':'Decisions and revisions','documents':'Required documents and evidence status','statements':'Reported statements',
           'risks':'Risks and evidence gaps','dates':'Reported dates / events (check context)','questions':'Open questions',
           'legal':'Legal references and interpretations','context':'Commitment context / review'}
    for key,title in names.items():
        lines=structured[key]
        if lines:out+=panel(title,'<p>'+'</p><p>'.join(line(e) for e in lines)+'</p>')
    return out+panel('All span predictions',table(['Turn','Speaker','Text','Role'],[[link(s['turn_id'],tab='Transcript',start=s['offset_start'],end=s['offset_end']),esc(s['speaker']),esc(s['text']),esc(p)] for s,p in items]))

def showfile(c,v,args,state):
    out='<h1>Source files</h1><p>Private · Client '+c.upper()+'</p>'
    available=files(c)
    out+=' '.join(src(n) for n in available if n not in public)
    out+='<p>Shared law and OCR samples</p>'+' '.join(src(n) for n in public)
    out+='<form method="post" enctype="multipart/form-data"><input type=file name=file accept=".pdf" required><label><input type=checkbox name=hi> Hindi</label> <button>Inspect PDF</button></form>'
    out+=link('Simulate unreadable PDF',tab='Files',fail=1)
    if args.get('blocked'):
        return out+'<p class="status">Upload blocked: this known private document is outside the selected matter.</p>'
    if args.get('fail'):
        try:extract(b'unreadable')
        except Exception as e:return out+'<p>Cannot read PDF. Retry with a valid copy. Diagnostic · PDF open / '+type(e).__name__+'</p>'
    if 'doc' not in args:return out
    name=args['doc']
    if name=='upload' and c in state['uploads']:
        alias,blob,hi=state['uploads'][c]
        page=1
        for key,(p,n) in available.items():
            if digest(blob)==digest(p.read_bytes()):
                out+='<p>Identical bytes · '+esc(alias)+' = '+src(key)+'</p>'
                if not args.get('ocr'):return out+'<p>Use the linked original to inspect this page.</p>'
                name=key
                page=n
                hi='_hi' in name
                break
    elif name in available:
        p,page=available[name]
        blob=p.read_bytes()
        hi='_hi' in name
    else:return out+'<p>Source unavailable in this matter.</p>'
    out+='<h2>'+esc(name)+' · page '+str(page)+'</h2><small>'+digest(blob)+'</small>'
    if name=='response_v1.pdf':out+='<p>A newer copy exists. Current selection · '+v+'</p>'
    try:
        with pdf.open(stream=blob,filetype='pdf') as doc:
            import base64
            png=doc[page-1].get_pixmap(matrix=pdf.Matrix(1.25,1.25)).tobytes()
        out+='<div class=split><img alt="Source page" src="data:image/png;base64,'+base64.b64encode(png).decode()+'"><div>'
        t,method=extract(blob,page,hi,bool(args.get('ocr')))
        out+='<b>'+method+'</b> '+link('Retry OCR',tab='Files',doc=name,ocr=1)+'<p>'
        quote=args.get('quote','')
        out+=(esc(t).replace(esc(quote),'<mark>'+esc(quote)+'</mark>') if quote else esc(t))+'</p>'
        for typ,pat in entities.items():
            vals=list(dict.fromkeys(re.findall(pat,t)))
            if vals:out+='<p>'+typ+' · '+' '.join(src(name,x,x) for x in vals)+'</p>'
    except Exception as e:out+='<p>PDF read / OCR failed · '+esc(str(e))+'</p>'
    return out+'</div></div>'
def research(c,v,args):
    qs=questions() if c=='a' else rows('evaluation/retrieval_queries')[:-1]
    out='<h1>Research library</h1>'+metric_cards([('Source records',f'{lib.coverage[0]:,}','Shared public corpus'),('Indexed words',f'{lib.coverage[1]:,}','Full supplied text'),('Search passages',f'{len(lib.parts):,}','BM25 + latent semantic vectors')])
    out+=' '.join(link(r['query_id'] if i<9 else 'Read petition',tab='Research',case=i) for i,r in enumerate(qs))
    q=qs[int(args['case'])].copy() if 'case' in args else dict(question=args.get('q',''),court=args.get('court'),decision_date_to=args.get('until'),document_type=args.get('kind'))
    mode=args.get('mode','Hybrid')
    def select(key,values,current):
        return '<select name="'+key+'">'+''.join('<option value="'+x+'" '+('selected' if x==current else '')+'>'+(x or 'Any')+'</option>' for x in values)+'</select>'
    graph=bool(args.get('graph')) and mode=='Hybrid'
    out+='<form><input type=hidden name=tab value=Research><input class=wide name=q required placeholder="Ask a question about the supplied law" value="'+esc(q['question'])+'">'
    out+=select('mode',['Hybrid','Sparse','Dense','Rank1','Rank2'],mode)+' Court '+select('court',['','Supreme Court of India'],q.get('court'))+' Type '+select('kind',['','judgment','statutory_extract'],q.get('document_type'))
    out+=' Through <input type=date name=until value="'+esc(q.get('decision_date_to') or '')+'"><label><input type=checkbox name=graph '+('checked' if graph else '')+'> Graph (Hybrid)</label><button>Search</button></form>'
    out+='<small>Missing metadata is excluded only by an active restriction. Rank'+str(lib.preferred)+' is the validation choice. Graph uses Hybrid alone.</small>'
    if not q['question']:return out
    rank,paths,cached=lib.cached_rank(q,c,v,mode,graph)
    out+='<p class=muted>Retrieval: '+('reused scoped result' if cached else 'computed fresh result')+'</p>'
    if graph:
        out+='<p>'+('No eligible link from top results.' if not paths else '')+'</p>'
        for k,a,b,reason in paths:out+=link(k,tab='Source',id=k,start=a,end=b)+esc(reason)+'<blockquote>'+esc(lib.docs[k]['text'][a:b])+'</blockquote>'
    out+='<h2>Extractive answer</h2><p class=muted>Selected source sentences may include arguments as well as findings. Check the highlighted source and any limitations before use.</p><section class=answer>'
    ans=lib.answer(q,rank)
    if paths and rank and 'operative text' in paths[0][3]:
        k,a,b,_=paths[0]
        quote=lib.docs[k]['text'][a:b].split('Explanation')[0].strip()
        out+='<blockquote>'+esc(quote)+' … '+link('Graph source',tab='Source',id=k,start=a,end=b)+'</blockquote>'
        ans=[r for r in ans if not (r[2]==k and r[3]<b and r[4]>a)]
    if not ans and not paths:out+='<p>Insufficient matching evidence.</p>'
    for sentence,i,k,a,b in ans:out+='<p>'+esc(sentence)+' '+link('['+str(rank.index(i)+1)+']',tab='Source',id=k,start=a,end=b)+'</p>'
    out+='</section><h2>Ranked passages <small>'+str(len(rank))+' results</small></h2>'
    scores={}
    if mode.startswith('Rank'):
        pool=lib.cached_rank(q,c,v,'Hybrid')[0]
        scores=dict(zip(pool,lib.rerank_values(q,pool,int(mode[-1]))))
    for j,i in enumerate(rank):
        k,a,b=lib.parts[i]
        out+=panel(str(j+1)+' · '+lib.docs[k]['title']+(f' · Score {scores[i]:.3f}' if i in scores else ''), '<div class=metadata>'+esc(k)+' · '+esc(str(lib.docs[k].get('decision_date') or 'Date unavailable'))+' · Characters '+str(a)+'–'+str(b)+'</div><p>'+esc(lib.text(i))+'</p>'+link('Open source',tab='Source',id=k,start=a,end=b))
    return out
def source(c,args):
    if args['tab']=='Transcript':
        if c!='a':raise PermissionError
        t=Path('data/meetings/client_a_meeting.txt').read_text(encoding='utf8')
        title='Client A meeting'
        a,b=int(args['start']),int(args['end'])
        pages=''
    else:
        if 'part' in args:k,a,b=lib.parts[int(args['part'])]
        else:k,a,b=args['id'],int(args['start']),int(args['end'])
        d=lib.docs[k]
        title=d['title']+' · '+k
        t=d['text']
        pages=' '.join('<a target="_blank" href="/law/'+k+'#page='+str(p['page'])+'">PDF page '+str(p['page'])+'</a>' for p in d.get('page_map') or [] if a<p['offset_end'] and b>p['offset_start'])
    return '<h2>'+esc(title)+'</h2>'+pages+f' · Characters {a}–{b}<article>'+esc(t[:a])+'<mark id=hit>'+esc(t[a:b])+'</mark>'+esc(t[b:])+'</article><script>document.getElementById("hit").scrollIntoView({block:"center"})</script>'
def tests(c):
    if c!='a':
        return '<h1>Evaluation</h1><p>Client A evaluation contains private examples. Switch to Client A to inspect its results.</p>'
    out='<h1>Evaluation</h1><p>Full corpus · 50% reference overlap on matching source and version</p>'
    hy=metrics['search']['Hybrid']['mean']
    out+=metric_cards([('Hybrid Recall@5',f'{hy[0]:.1%}','Ten public queries'),('Hybrid MRR@5',f'{hy[1]:.3f}','Ten public queries'),('Claim checks',str(sum(r[1]==r[2] for r in metrics['checks']))+' / '+str(len(metrics['checks'])),'Supplied test cases')])
    old=json.loads(Path('baseline/results.json').read_text())
    out+='<h2>Retrieval comparison</h2>'
    out+=table(['Method','Queries','Baseline Recall','Current Recall','Baseline MRR','Current MRR'],[[esc(k),len(v['results']),f"{old['search'][k]['mean'][0]:.3f}",f"{v['mean'][0]:.3f}",f"{old['search'][k]['mean'][1]:.3f}",f"{v['mean'][1]:.3f}"] for k,v in metrics['search'].items()])
    out+='<p class=muted>Baseline and current runs use the same reference matching rule. Earlier results motivated this revision; settings were fixed before its public run. Private questions are the independent test.</p>' 
    out+='<p>Graph paths cannot override court filters. Rankers overfit a small validation sample. The public references are incomplete.</p>'
    if c=='a':
        out+=panel('Search predictions and offsets','<pre>'+esc(json.dumps(metrics['search'],indent=2))+'</pre>')
        results=list(claims())
        out+='<h2>Citation checks</h2><p>'+str(sum(r[2]==r[-1] for r in results))+'/9 correct · Rules cover narrow wording only.</p>'
        evidence=rows('references/claim_checks')
        for r,test in zip(results,evidence):
            e=test['cited_evidence']
            if r[4]:
                r[4]=esc(r[4])+(src(Path(e['source_file']).name,'Open',r[4]) if 'source_file' in e else link('Open',tab='Source',id=e['document_id'],start=e['offset_start'],end=e['offset_end']))
        for r in results:
            for j in (0,1,3,5):r[j]=esc(str(r[j]))
            r[2]='<span class="pill '+('pass' if r[2]=='supported' else 'warn')+'">'+esc(r[2])+'</span>'
        out+='<div class=claim-table>'+table(['ID','Claim','Decision','Reason','Evidence','Expected'],results)+'</div>'
        role_metrics=json.loads(role_metrics_path().read_text())
        out+='<h2>Meeting model</h2><p>'+('Externally pretrained compact BERT' if role_metrics_path().name=='roles_bert.json' else 'Local SVD baseline · external pretrained run pending')+'</p>'
        evaluation=role_metrics['public_eval']
        out+=metric_cards([('Initial macro-F1',f"{evaluation['initial']['macro avg']['f1-score']:.1%}",'337 public spans'),('Trained macro-F1',f"{evaluation['tuned']['macro avg']['f1-score']:.1%}",'337 public spans'),('Selected epoch',str(role_metrics['selected']),'Based on dev split')])
        out+=table(['Role','Count','Initial P','Initial R','Initial F1','Tuned P','Tuned R','Tuned F1'],[[esc(k),int(v['support']),*[f"{evaluation['initial'][k][m]:.3f}" for m in ('precision','recall','f1-score')],*[f"{v[m]:.3f}" for m in ('precision','recall','f1-score')]] for k,v in evaluation['tuned'].items() if isinstance(v,dict) and k not in ('macro avg','weighted avg')])
        for f in ['entities.json',str(role_metrics_path()),'training.json','pairs.jsonl']:
            out+=panel(f,'<pre>'+esc(Path(f).read_text(encoding='utf8'))+'</pre>')
    if Path('ocr_results.json').exists():
        out+='<h2>OCR evaluation</h2>'+table(['Scan','Characters','Errors','CER'],[[esc(Path(r['path']).name),r['reference_chars'],r['errors'],f"{r['CER']:.2%}"] for r in json.loads(Path('ocr_results.json').read_text(encoding='utf8'))])
    out+='<h2>Hybrid benchmark</h2><p>Ten questions × three rounds. Identical top 20 orders. RSS measured at end of each run.</p>'
    if 'hardware' in metrics:
        out+='<p class=metadata>'+esc(str(metrics['hardware']))+'</p>'
        return out+table(['Cache','Requests','Hits','Mean ms','Median ms','RAM MB','Recall@5','MRR@5'],[[r['cache'],r['requests'],r['hits'],round(r['ms_per_query'],2),round(r['median_ms'],2),round(r['rss_MB'],2),f"{r['recall_at_5']:.3f}",f"{r['mrr_at_5']:.3f}"] for r in metrics['benchmark']])
    return out+table(['Cache','ms/request','RAM MB'],[[r['cache'],round(r['ms_per_query'],2),round(r['rss_MB'],2)] for r in metrics['benchmark']])
def home(req):
    sid=req.cookies.get('sid')
    if sid not in states:
        sid=secrets.token_hex(16)
        states[sid]=dict(c='a',version='v1',uploads={})
    state=states[sid]
    args=req.query_params
    if args.get('client') in ('a','b'):
        state['c']=args['client']
        return RedirectResponse('/',303)
    c=state['c']
    if c=='a' and args.get('version') in ('v1','v2'):state['version']=args['version']
    v=state['version']
    tab=args.get('tab','Review')
    nav='<header><b>Vaidh</b><nav aria-label=Main>'+''.join('<span class="'+('active' if tab==n else '')+'">'+link(n,tab=n)+'</span>' for n in ['Review','Files','Research','Evaluation'])+'</nav><span class=client>Client '+c.upper()+' · '+link('Switch to '+('B' if c=='a' else 'A'),client='b' if c=='a' else 'a')+'</span></header>'
    try:
        body={'Review':lambda:review(c,v),'Files':lambda:showfile(c,v,args,state),'Research':lambda:research(c,v,args),'Evaluation':lambda:tests(c),'Source':lambda:source(c,args),'Transcript':lambda:source(c,args)}[tab]()
    except Exception as e:body='Request unavailable · '+esc(tab)+' / '+type(e).__name__
    res=HTMLResponse('<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width"><title>Vaidh · '+esc(tab)+'</title><style>'+Path('style.css').read_text()+'</style>'+nav+'<main>'+body+'</main>',headers={'Cache-Control':'no-store','Referrer-Policy':'no-referrer'})
    res.set_cookie('sid',sid,httponly=True,samesite='strict')
    return res
async def upload(req):
    state=states.get(req.cookies.get('sid'))
    if not state:return RedirectResponse('/',303)
    c=state['c']
    async with req.form() as form:
        f=form['file']
        blob=await f.read(15000001)
        if len(blob)>15000000:return Response('15 MB maximum',413)
        other='b' if c=='a' else 'a'
        sha=digest(blob)
        if any(name not in public and digest(path.read_bytes())==sha for name,(path,_) in files(other).items()):
            return RedirectResponse('/?tab=Files&blocked=1',303)
        state['uploads'][c]=(f.filename,blob,'hi' in form)
    return RedirectResponse('/?tab=Files&doc=upload',303)
def law(req):
    key=req.path_params['key']
    if key not in lib.docs or not key.startswith('statute-'):return Response(status_code=404)
    return Response(Path('data/raw_pdfs/'+key.replace('-extract','_source_en.pdf')).read_bytes(),media_type='application/pdf')
app=Starlette(routes=[Route('/',home),Route('/',upload,methods=['POST']),Route('/law/{key}',law)])
if __name__=='__main__':uvicorn.run(app,host='127.0.0.1',port=8000,access_log=False)
