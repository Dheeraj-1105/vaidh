from playwright.sync_api import sync_playwright
import shutil
from pathlib import Path
with sync_playwright() as p:
    browser=p.chromium.launch()
    tab=browser.new_page()
    tab.set_default_timeout(4000)
    def visit(q=''):
        tab.goto('http://127.0.0.1:8000/?'+q)
        t=tab.locator('body').inner_text()
        print(q,t[:155])
        return t
    assert '28 March' in visit()
    assert '30 March' in visit('version=v2')
    tab.get_by_text('Open original citation').click()
    assert '28 March' in tab.locator('mark').first.inner_text()
    assert '9/9' in visit('tab=Evaluation')
    assert 'no-dues' in visit('tab=Research&case=9')
    assert 'section 74' in visit('tab=Research&case=8&graph=1').lower()
    assert 'Cannot read' in visit('tab=Files&fail=1')
    visit('tab=Files')
    tab.set_input_files('input[type=file]','data/raw_pdfs/statute_contract_source_hi_duplicate.pdf')
    tab.get_by_text('Inspect PDF').click()
    tab.get_by_text('Identical bytes',exact=False).first.wait_for(timeout=60000)
    assert '160,000' in visit('client=b')
    for s in ['tab=Files&doc=petition.pdf','tab=Transcript&start=1&end=300','tab=Evaluation','tab=Research&case=9']:
        assert 'A-CEDAR' not in visit(s)
        assert all(t not in tab.content() for t in ['Aster Components','Arjun','80,000 was received','A-CEDAR'])
    browser.close()
