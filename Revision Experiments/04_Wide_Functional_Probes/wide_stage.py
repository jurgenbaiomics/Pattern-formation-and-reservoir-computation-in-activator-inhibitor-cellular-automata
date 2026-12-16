from pathlib import Path
import sys
from wide_design import lock_read
from wide_compute import run_stage
from wide_selection import read_selection

def main():
    stage,out,resume=sys.argv[1],Path(sys.argv[2]).resolve(),sys.argv[3]=='1'
    root=Path(__file__).resolve().parent
    doc=lock_read(out,root)
    if stage=='screen':configs=doc['screen_configs']
    elif stage=='tune':configs=read_selection(out,doc)
    elif stage=='confirm':
        if not (out/'stages'/'tune'/'VERIFY_PASS.json').is_file():
            raise RuntimeError('Stage B must be independently verified before Stage C')
        configs=doc['confirmation_configs']
        screen_ids=set(c['id'] for c in doc['screen_configs'])
        selected_ids=set(c['id'] for c in read_selection(out,doc))
        if any(c['id'] in screen_ids|selected_ids for c in configs):
            raise RuntimeError('Stage C contains screened/selected config; no longer independent')
    else:raise ValueError(stage)
    run_stage(root,out,stage,configs,resume)

if __name__=='__main__':main()
