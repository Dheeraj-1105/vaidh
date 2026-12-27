from pathlib import Path
from zipfile import ZipFile
import shutil,sys
root=Path('data')
if (root/'required_inputs.json').exists():
    print('Data folder already present')
    sys.exit(0)
packs=list(Path('.').glob('Applied_AI_Student_Pack*.zip'))
if len(packs)!=1:sys.exit('Place one original Applied_AI_Student_Pack ZIP beside setup_data.py, or copy its data folder here.')
with ZipFile(packs[0]) as z:
    for entry in z.infolist():
        if not entry.filename.startswith('Applied_AI_Student_Pack/data/') or entry.is_dir():continue
        dest=Path(entry.filename.split('/',1)[1])
        if not dest.resolve().is_relative_to(root.resolve()):raise ValueError('Unexpected archive path')
        dest.parent.mkdir(parents=True,exist_ok=True)
        with z.open(entry) as src,dest.open('wb') as out:shutil.copyfileobj(src,out)
assert (root/'required_inputs.json').exists()
