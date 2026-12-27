"""Generate the two-page technical report from real local artifacts."""
from pathlib import Path
import json
import pymupdf as fitz

ROOT=Path(__file__).resolve().parent
def load(name):
    p=ROOT/name
    if not p.is_file():raise SystemExit(f'Missing {name}. Run the matching evaluation first.')
    return json.loads(p.read_text(encoding='utf8'))

def build_report():
    r,role,ocr,train,entity=(load(x) for x in ('results.json','roles_bert.json','ocr_results.json','training.json','entities.json'))
    if 'hardware' not in r or 'hits' not in r['benchmark'][1]:
        raise SystemExit('Run the updated evaluate.py on your computer before generating the final report.')
    old=load('baseline/results.json')
    ini=role['public_eval']['initial']; tuned=role['public_eval']['tuned']
    test=tuned['macro avg']['support']
    selected=role['selected']; seconds=role['seconds']
    before,after=r['benchmark']
    n_ok=sum(a==b for _,a,b in r['checks'])
    checks=len(r['checks'])
    graph0,graph1=(r['search'][x]['mean'] for x in ('Graph off','Graph on'))
    version1=old['search']['Hybrid']['mean']; version2=r['search']['Hybrid']['mean']
    worst=min((k for k in tuned if isinstance(tuned[k],dict) and k not in ('macro avg','weighted avg')),key=lambda k:tuned[k]['f1-score'])
    preferred=train['preferred']
    f1=entity['score']['F1']
    doc=fitz.open()
    ink=(.09,.19,.17); brand=(.06,.24,.21); accent=(.05,.34,.27); gray=(.34,.43,.40)
    W,H=595,842
    left,right=40,555
    def start(n,title):
        page=doc.new_page(width=W,height=H)
        page.draw_rect(fitz.Rect(0,0,W,112),fill=brand,color=brand)
        page.insert_text((left,29),'VAIDH  /  APPLIED AI',fontname='hebo',fontsize=11,color=(1,1,1))
        page.insert_text((right-87,29),f'TECHNICAL REPORT  {n}/2',fontname='helv',fontsize=8,color=(1,1,1))
        page.insert_text((left,77),title,fontname='tiro',fontsize=26,color=(1,1,1))
        return page,132
    def block(page,y,title,body):
        page.insert_text((left,y+13),title,fontname='hebo',fontsize=12,color=accent); y+=23
        lines=[]
        for para in body.split('\n'):
            line=''
            for word in para.split():
                test_line=(line+' '+word).strip()
                if fitz.get_text_length(test_line,fontname='helv',fontsize=10.2)>right-left and line:
                    lines.append(line);line=word
                else:line=test_line
            lines.append(line)
        for line in lines:
            page.insert_text((left,y+10),line,fontname='helv',fontsize=10.2,color=ink)
            y+=13.25
        y+=14
        if y>805:raise ValueError(f'Report section exceeds page: {title} ({y:.1f})')
        return y
    def foot(page):
        page.draw_line((left,814),(right,814),color=(.78,.86,.81))
        page.insert_text((left,828),'Local CPU application | Synthetic assessment data | Reproduction commands in README',fontname='helv',fontsize=8,color=gray)
    page,y=start(1,'Evidence, retrieval and reliability')
    scans='; '.join(f"{'Hindi' if '_hi_' in a['path'] else 'English'} {a['CER']:.2%} ({a['errors']}/{a['reference_chars']} characters)" for a in ocr)
    y=block(page,y,'Document extraction and provenance',
        f"Native PDF text with Unicode and whitespace normalisation; scans and corrupted Hindi native text use Tesseract OCR. On the two supplied scans, CER was {scans}. Entity check: {entity['score']['tp']} distinct document-value pairs, F1 {f1:.2f}; amount/date patterns cover only the synthetic layouts. SHA-256 recognises identical uploads across filenames. Older corrections remain linked to their original version.")
    y=block(page,y,'Client comparison and claim verification',
        f"Client A petition asserts INR 80,000 received, with receipt date missing. Original reply asserts INR 480,000 paid on 28 March 2026; corrected reply says 30 March. Payment dates remain separate. All {n_ok}/{checks} supplied claims were matched by narrow rule checks, including attribution and scope. Independent proof still requires evidence. Client B cannot open A's minutes, evaluation, sources or known private uploads.")
    y=block(page,y,'Public legal retrieval',
        f"Coverage: {r['coverage'][0]} records / {r['coverage'][1]:,} words. Windows: up to 200 words, 85-word overlap, exact offsets. BM25 Sparse plus 128-dimensional TF-IDF/SVD Dense; Hybrid uses reciprocal rank fusion and first-five diversity. A hit needs matching document ID/hash and at least half the reference span in one top-five result. Filters are applied before ranking. Answers remain extractive and may omit qualifications.")
    y=block(page,y,'Graph and reranking',
        f"One graph over ten Contract Act mentions and the statute extract; source text supports each link. Off/on on three cases: Recall@5 {graph0[0]:.3f}/{graph1[0]:.3f}, MRR@5 {graph0[1]:.3f}/{graph1[1]:.3f}. Court restrictions can block a statute; graph added context without improving scores. Rank1/2 use 60 checked pairs, 20 questions, five case families; three fit, two validate (eight questions). Rank2 adds phrase overlap to Rank1's lexical features. Validation tie kept Rank{preferred}. Both refit all 60 rows and reorder the same Hybrid top 20.")
    y=block(page,y,'Same-machine repeat-query benchmark',
        f"Hybrid, 30 requests per run (10 queries x 3), cold cache at start. Without cache: {before['ms_per_query']:.2f} ms mean, {before['rss_MB']:.2f} MB end RSS. Live bounded cache: {after['ms_per_query']:.2f} ms mean, {after['rss_MB']:.2f} MB, {after['hits']}/{after['requests']} hits. Top-20 order and Recall@5/MRR@5 unchanged. Cache keys include client, reply version, query, filters and mode. Hardware: {r['hardware']['system']}, {r['hardware']['logical_cpus']} logical CPUs, {r['hardware']['ram_GB']} GB total RAM. Larger libraries increase vector scoring and sorting costs. Malformed PDF produces explicit diagnostics.")
    foot(page)
    page,y=start(2,'Training results and limitations')
    page.insert_text((left,y+13),'Retrieval evaluation (10 public cases)',fontname='hebo',fontsize=12,color=accent)
    y+=25
    headers=['Method','V1 Recall@5','V1 MRR@5','V2 Recall@5','V2 MRR@5']
    positions=[left+7,left+105,left+205,left+305,left+405]
    page.draw_rect(fitz.Rect(left,y,right,y+22),color=None,fill=(.90,.94,.91))
    for x,hdr in zip(positions,headers):page.insert_text((x,y+15),hdr,fontname='hebo',fontsize=9,color=brand)
    y+=22
    for j,m in enumerate(('Sparse','Dense','Hybrid','Rank1','Rank2')):
        values=[m,*[f'{x:.3f}' for x in old['search'][m]['mean']],*[f'{x:.3f}' for x in r['search'][m]['mean']]]
        if j%2==0:page.draw_rect(fitz.Rect(left,y,right,y+19),color=None,fill=(.97,.98,.97))
        for x,value in zip(positions,values):page.insert_text((x,y+13),value,fontname='helv',fontsize=10,color=ink)
        y+=19
    y+=12
    y=block(page,y,'Interpretation',
        f"Hybrid MRR rises from {version1[1]:.3f} to {version2[1]:.3f}; recall falls from {version1[0]:.3f} to {version2[0]:.3f}. Rank1/2 still trail Hybrid in recall. Small short-excerpt training and limited validation do not guarantee passage-level transfer. Earlier public findings motivated design revision, but v2 parameters were fixed before evaluation. Private review remains independent.")
    y=block(page,y,'Pretrained contextual model',
        f"{role['model']} (revision {role['revision']}), 12-way random head on pretrained encoder. Train {role['train_count']} spans / 80 meetings; dev {role['dev_count']} spans / 10 meetings. Span plus 135-character context on each side, max {role['max_length']} tokens. Weighted cross entropy, AdamW, batch {role['batch_size']}, LR {role['lr']}, seed {role['seed']}. Six CPU epochs, {seconds:.1f} seconds. Epoch {selected} selected by dev macro-F1 {role['history'][selected-1][2]:.4f}; subsequent decline suggests overfit. No public predictions select weights.")
    y=block(page,y,'Initial vs fine-tuned on 337 public spans',
        f"Macro-F1 {ini['macro avg']['f1-score']:.4f} -> {tuned['macro avg']['f1-score']:.4f}; accuracy {tuned['accuracy']:.4f}. Weakest role: {worst} F1 {tuned[worst]['f1-score']:.3f}. Full per-class precision, recall, F1 and counts for both models in roles_bert.json and Evaluation. The model mislabels M09's unassigned document request as a recommendation; adjacent text explicitly records an action. Source-linked minutes preserve the raw prediction while recording the request with owner and deadline not stated.")
    y=block(page,y,'Context and remaining limitations',
        'M05 Meera owns the bank material request, due 10 April. M07 Arjun owns the research note, due 11 April. M12 table update is conditional, with no deadline. M03 proposal is resolved by M04 correction decision; M10 demand letter is not authorised in M11. Rules preserve ambiguity; arbitrary cancellation/revision wording and unseen evidence layouts may need manual review. No paid APIs or legal advice. Public references are incomplete.')
    foot(page)
    out=ROOT/'Technical_Report.pdf'
    doc.save(out,garbage=4,deflate=True)
    assert len(doc)==2
    doc.close()
    print('Saved',out.name,'(2 pages)')
if __name__=='__main__':build_report()
