"""Create a single-root, reproducible ZIP and verify that every entry matches disk."""
from __future__ import annotations
import hashlib
from pathlib import Path
import zipfile

root=Path(__file__).resolve().parent
outfile=root.parent/'XMEM_R1_04_CONFIRMATION_FULL.zip'
exclude={'MANIFEST_SHA256.txt','R1_04_RUN_PID.txt'}

def add_me(f:Path)->bool:
    r=f.relative_to(root)
    if not f.is_file() or f.name in exclude or f.suffix=='.pyc':return False
    if any(x in ('__pycache__','_PDF_RENDER_QA','.ipynb_checkpoints') for x in r.parts):return False
    return True

files=sorted([p for p in root.rglob('*') if add_me(p)],key=lambda p:str(p.relative_to(root)))
lines=['# Relative path SHA256; path root = XMEM_R1_04_CONFIRMATION']
for p in files:
    rel=p.relative_to(root).as_posix()
    h=hashlib.sha256(p.read_bytes()).hexdigest()
    lines.append(f'{h}  {rel}')
manifest=root/'MANIFEST_SHA256.txt'
manifest.write_text('\n'.join(lines)+'\n',encoding='utf-8')
with zipfile.ZipFile(outfile,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    z.write(manifest,arcname=root.name+'/MANIFEST_SHA256.txt')
    for p in files:
        z.write(p,arcname=root.name+'/'+p.relative_to(root).as_posix())
with zipfile.ZipFile(outfile) as z:
    bad=z.testzip()
    assert bad is None,bad
    names=z.namelist()
    assert len(names)==len(files)+1
    assert len(names)==len(set(names))
    for p in files:
        actual=z.read(root.name+'/'+p.relative_to(root).as_posix())
        assert hashlib.sha256(actual).digest()==hashlib.sha256(p.read_bytes()).digest()
    for must in ('run04.py','verify04.py','analyze04.py','test04.py','RUN_WINDOWS.ps1',
                 'RESULTS_CONFIRM/R1_04_VERIFY_RECEIPT.json','RESULTS_CONFIRM/raw_memory_features.npz',
                 'R1_04_RESULTS_NOTEBOOK.ipynb','XMEM_R1_04_SCIENTIFIC_CONFIRMATION_REPORT.pdf'):
        assert root.name+'/'+must in names,must
print(f'ZIP PASS: {outfile} | {outfile.stat().st_size/2**20:.2f} MiB | {len(names)} files')
