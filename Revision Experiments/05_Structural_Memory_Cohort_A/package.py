from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
import hashlib

root=Path(__file__).parent
manifest=[]
include=[]
for p in sorted(root.rglob('*')):
    if not p.is_file():continue
    rel=p.relative_to(root)
    if any(part in ('PILOT_SMOKE','PILOT_SMOKE_V2','PILOT_FIXED_PROJECTION','_PDF_QA','__pycache__') for part in rel.parts):continue
    if p.suffix=='.pyc':continue
    if p.name in ('MANIFEST_SHA256.txt', 'package.py'):
        # package.py is included in the output archive but not manifested to avoid self refs
        if p.name=='package.py':include.append(p)
        continue
    include.append(p)
    manifest.append((hashlib.sha256(p.read_bytes()).hexdigest(),rel.as_posix()))
(root/'MANIFEST_SHA256.txt').write_text(''.join(f'{hash}  {name}\n' for hash,name in manifest),encoding='ascii')
include.append(root/'MANIFEST_SHA256.txt')
dest=root.parent/'XMEM_R1_03_FRESH_EXPERIMENT_FULL.zip'
with ZipFile(dest,'w',compression=ZIP_DEFLATED,compresslevel=7) as z:
    for f in include:
        z.write(f,arcname='XMEM_R1_FRESH_EXP/'+f.relative_to(root).as_posix())
with ZipFile(dest) as z:
    bad=z.testzip()
    assert bad is None,bad
print('created',dest,'bytes',dest.stat().st_size,'entries',len(include),
      'sha256',hashlib.sha256(dest.read_bytes()).hexdigest())
print('manifest',root/'MANIFEST_SHA256.txt')
