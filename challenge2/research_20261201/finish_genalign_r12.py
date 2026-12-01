import sys
from pathlib import Path
import subprocess,json
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable);subprocess.run([str(C),'generative_alignment_r12.py'],check=True);names=['r12_genalign_'+m+'_a'+str(a) for m in ['both','restore'] for a in [25,50,100]];subprocess.run([str(S),'score_round.py',*names,'--workers','2'],check=True);(R/'research_r12/generative_alignment_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate numerical scoring after complete outputs','github_modified':False}))
