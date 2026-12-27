from starlette.testclient import TestClient
from app import app,lib
from evidence import *
from meetings import minutes
client=TestClient(app)
def test(q,expected):
    r=client.get('/?'+q)
    assert r.status_code==200 and expected in r.text,(q,r.text[-300:])
    print('PASS',q,expected)
    return r.text
assert lib.coverage==(244,1000000)
assert all(r[2]==r[5] for r in claims())
assert payment('Received only INR 13,000.')['Payment date'][0] is None
assert payment('INR 230,400 was paid on 11 June 2022.')['Amount'][0]=='INR 230,400'
test('','28 March 2026')
test('version=v2','30 March 2026')
test('tab=Files&doc=response_v1.pdf','A newer copy exists')
test('tab=Evaluation','9/9')
test('tab=Research&case=9','no-dues')
test('tab=Research&case=8&graph=1','operative text')
test('tab=Research&q=payment&mode=Rank1','Extractive answer')
test('tab=Files&fail=1','Cannot read')
test('tab=Transcript&start=0&end=100','Nisha')
test('tab=Source&part=1','Characters')
f=Path('data/raw_pdfs/statute_contract_source_hi_duplicate.pdf')
r=client.post('/',files={'file':(f.name,f.read_bytes(),'application/pdf')})
assert 'Identical bytes' in r.text
test('client=b','160,000')
for q in ['tab=Files&doc=petition.pdf','tab=Transcript&start=1&end=300','tab=Evaluation','tab=Research&case=9','tab=Files&doc=upload']:
    assert all(x not in client.get('/?'+q).text for x in ('Aster Components','A-CEDAR','Arjun','Meera','80,000 was received'))
try:list(minutes('b'))
except PermissionError:pass
else:raise AssertionError()
print('PASS client isolation')
from search import questions
for q in questions():
    ranking,paths=lib.rank(q)
    for sentence,i,k,a,b in lib.answer(q,ranking):
        assert clean(lib.docs[k]['text'][a:b])==sentence
        assert lib.parts[i][0]==k
        assert lib.parts[i][1]<=a<b<=lib.parts[i][2]
    for run in ('Rank1','Rank2'):
        assert set(lib.rank(q,run)[0])==set(ranking)
print('PASS exact answer offsets and fixed rerank pools (10 queries)')
from minute_check import show
structured=show()
pending=structured['actions']
assert any(x.owner=='Meera' and x.due=='10 April 2026' for x in pending)
assert any(x.owner=='Arjun' and x.due=='11 April 2026' for x in pending)
assert any(x.owner=='not stated' and x.due=='not stated' and 'certificate' in x.evidence.quote.lower() for x in pending)
assert any(x.owner=='Arjun' and x.due=='not stated' and 'comparison table' in x.evidence.quote.lower() for x in pending)
assert not any('demand letter' in x.evidence.quote.lower() and x.status not in ('Not authorised / cancelled','Needs review') for x in pending)
assert any('demand letter' in x.evidence.quote.lower() and x.resolution and x.resolution.turn=='M11' for x in structured['proposals'])
print('PASS action ownership, dates, revised decision and rejected proposal')
q=questions()[0]
lib.clear_rank_cache()
a,_,h=lib.cached_rank(q,'a','v1')
assert not h
assert lib.cached_rank(q,'a','v1')[2]
assert not lib.cached_rank(q,'a','v2')[2]
assert not lib.cached_rank(q,'b','v1')[2]
assert lib.cached_rank(q,'b','v1')[2]
assert a==lib.rank(q)[0]
print('PASS live cache isolated by client and version')

# Even a renamed known private PDF cannot be imported into the wrong matter.
client.get('/?client=b')
foreign=Path('data/matters/matter-a/petition.pdf')
response=client.post('/',files={'file':('renamed.pdf',foreign.read_bytes(),'application/pdf')})
assert 'Upload blocked' in response.text and 'Aster Components' not in response.text
print('PASS known cross-client upload blocked')
