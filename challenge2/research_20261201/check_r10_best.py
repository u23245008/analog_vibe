import sys
from pathlib import Path
import json,subprocess
R=Path(__file__).resolve().parent;C=Path(sys.executable);G=Path(sys.executable);S=Path(sys.executable);name='r10_learned_decoupled_a10_p100'
for exe,args in [(C,['evaluate_fidelity.py','--dataset',json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'],'--output',str(R/'runs'/name)]),(S,['group_scores_r10.py',name]),(S,['category_scores_r11.py',name]),(G,['quality_proxy.py',name,'--stride','1'])]:subprocess.run([str(exe),*args],check=True)
