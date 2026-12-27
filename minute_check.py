from pathlib import Path
from meetings import minutes,role_metrics_path,data
import argparse,json
from minute_review import build_minutes

def show(predictions=None):
    raw=Path('data/meetings/client_a_meeting.txt').read_text(encoding='utf8')
    if predictions:
        lookup={(r[0],r[1]):r[-1] for r in map(json.loads,Path(predictions).read_text(encoding='utf8').splitlines())}
        items=[(s,lookup[(mid,s['span_id'])]) for mid,s,_ in data('public_eval',True)]
        model='Saved BERT prediction file'
    else:
        items=list(minutes('a'))
        model=role_metrics_path().name
    result=build_minutes(items,raw)
    print('Model:',model)
    for section in ('actions','proposals'):
        print(section.upper())
        for a in result[section]:
            print(a.evidence.turn,'|',a.status,'|',a.owner,'|',a.due,'|',a.evidence.quote)
            if a.resolution:print('  Later evidence:',a.resolution.turn,a.resolution.quote)
    for section in ('decisions','documents','risks','dates'):
        print(section.upper(), len(result[section]))
    for key,values in result.items():
        for value in values:
            items=[value.evidence,*value.notes]+([value.resolution] if value.resolution else []) if hasattr(value,'evidence') else [value]
            for e in items:assert raw[e.start:e.end]==e.quote
    print('PASS exact minute source offsets')
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--predictions',help='Check saved predictions without loading model weights')
    args=parser.parse_args()
    show(args.predictions)
