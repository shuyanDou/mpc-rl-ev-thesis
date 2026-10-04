"""Directory entry point: python .../exp09_mpcc_mu {sweep,smoke,audit,analyze}."""
import argparse
import runpy
import sys
from pathlib import Path

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('mode',choices=['sweep','smoke','audit','analyze'])
args,remaining=parser.parse_known_args()
entry=Path(__file__).parent/({'sweep':'baseline'}.get(args.mode,args.mode)+'.py')
sys.argv=[str(entry),*remaining]
runpy.run_path(str(entry),run_name='__main__')
