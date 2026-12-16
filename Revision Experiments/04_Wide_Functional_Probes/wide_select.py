from pathlib import Path
import sys
from wide_selection import select
if __name__=='__main__':select(Path(sys.argv[1]).resolve(),Path(__file__).resolve().parent)
