"""Independent predictive experts: Noisy-only waveform consensus then fusion."""
import sys
from pathlib import Path
import json,subprocess
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable)
recipes=[{'name':f'r6_predictive_ensemble{int(w*100)}','parents':['r6_gap_predictor','r5_loco_diverse5'],'weights':[w,1-w]} for w in [.5,.75]]
path=R/'recipes_r6_predictive.json';path.write_text(json.dumps(recipes,indent=2));subprocess.run([str(C),'ensemble_recipe.py',str(path)],check=True)
tags=[]
for r in recipes:
 n=r['name'];tags.append(n);prefix=n+'_fusion'
 subprocess.run([str(C),'r4_decoupled_fusion.py','--base','r5_final_merge_envelope100','--expert',n,'--tag',prefix,'--magnitudes','.25','.4','.55','--phases','0','--preserve-rms'],check=True)
 tags.extend(prefix+f'_a{alpha}_p0' for alpha in [25,40,55])
subprocess.run([str(S),'score_round.py',*tags,'--workers','3'],check=True)
