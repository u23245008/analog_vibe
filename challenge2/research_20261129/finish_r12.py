import sys
from pathlib import Path
import subprocess,json
R=Path(__file__).resolve().parent;G=Path(sys.executable);S=Path(sys.executable);C=Path(sys.executable)
def call(exe,*args):subprocess.run([str(exe),*args],check=True)
for mode in ['shift128','progressive35']:
 call(G,'infer_r12.py','--mode',mode);tag='r12_'+mode;call(S,'score_round.py',tag,tag+'_native','--workers','2')
 if mode=='shift128':
  recipes=[{'name':'r12_lattice2','parents':['r9_gap_exact',tag],'weights':[.5,.5]}];(R/'research_r12/recipes_lattice.json').write_text(json.dumps(recipes,indent=2));call(C,'ensemble_recipe.py','research_r12/recipes_lattice.json');call(S,'score_round.py','r12_lattice2','--workers','1');tag='r12_lattice2'
 call(C,'r4_decoupled_fusion.py','--base','r11_joint_r11','--expert',tag,'--tag',tag+'_fusion','--magnitudes','.1','.25','.5','--phases','.5','1','--preserve-rms');names=[tag+'_fusion_a'+str(a)+'_p'+str(b) for a in [10,25,50] for b in [50,100]];call(S,'score_round.py',*names,'--workers','3')
(R/'research_r12/pipeline_complete.json').write_text(json.dumps({'complete':True,'provided_clean_use':'Separate scoring only after complete outputs','github_modified':False}))
