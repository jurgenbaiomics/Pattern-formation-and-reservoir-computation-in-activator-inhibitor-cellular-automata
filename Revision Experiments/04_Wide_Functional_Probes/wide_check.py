from pathlib import Path
import sys
from wide_design import lock_read
from wide_selection import read_selection
from wide_verify import verify

def main():
    stage,out=sys.argv[1],Path(sys.argv[2]).resolve()
    root=Path(__file__).resolve().parent
    doc=lock_read(out,root)
    if stage=='screen':configs=doc['screen_configs']
    elif stage=='tune':configs=read_selection(out,doc)
    elif stage=='confirm':configs=doc['confirmation_configs']
    else:raise ValueError(stage)
    verify(out,root,stage,configs)

if __name__=='__main__':main()
