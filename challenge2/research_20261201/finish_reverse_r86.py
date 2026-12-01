import sys
from pathlib import Path
import subprocess,json,time
R=Path(__file__).resolve().parent;G=Path(sys.executable);C=Path(sys.executable);S=Path(sys.executable)
def main():
 def call(exe,*args):subprocess.run([str(exe),*args],check=True,cwd=R)
 call(G,'reverse_unmatched_r86.py');call(C,'bounded_reverse_delta_r86.py');tags=['r86_unmatched_reverse']+[f'r86_reverse_delta_{mode}{s}' for mode in ['wave','envelope'] for s in [10,25,50]];call(S,'score_round.py',*tags,'--workers','3');root=R/'research_r86';root.mkdir(exist_ok=True);(root/'pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate numeric scoring after full outputs','candidates':tags,'github_modified':False}))
if __name__=='__main__':main()
