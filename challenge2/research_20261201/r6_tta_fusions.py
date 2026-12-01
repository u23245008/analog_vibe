"""Compose completed Noisy-only lattice estimates, then score saved outputs."""
import sys
from pathlib import Path
import json,subprocess
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable)
recipes=[{'name':'r6_loco_lattice4','parents':['r4_loco_dns','r6_loco_shift32','r6_loco_shift64','r6_loco_shift96'],'weights':[.25]*4},{'name':'r6_loco_diverse8','parents':['r5_loco_diverse5','r6_loco_shift32','r6_loco_shift64','r6_loco_shift96'],'weights':[.625,.125,.125,.125]}]
path=R/'recipes_r6_tta.json';path.write_text(json.dumps(recipes,indent=2))
subprocess.run([str(C),'ensemble_recipe.py',str(path)],check=True)
tags=[]
for recipe in recipes:
 n=recipe['name'];tag=n+'_fusion';subprocess.run([str(C),'r4_decoupled_fusion.py','--base','r5_final_merge_envelope100','--expert',n,'--tag',tag,'--magnitudes','0','.05','.15','--phases','.25','.5','.75','--preserve-rms'],check=True)
 tags.append(n);tags.extend(f'{tag}_a{alpha}_p{beta}' for alpha in [0,5,15] for beta in [25,50,75])
subprocess.run([str(S),'score_round.py','r6_loco_shift96',*tags,'--workers','3'],check=True)
