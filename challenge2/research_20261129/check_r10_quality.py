import sys
from pathlib import Path
import json,subprocess
R=Path(__file__).resolve().parent;C=Path(sys.executable);S=Path(sys.executable);G=Path(sys.executable)
def call(exe,*args):subprocess.run([str(exe),*args],check=True)
call(C,'ensemble_recipe.py','noisy_adaptation_r10/native_fusion_recipes.json')
call(S,'score_round.py','r10_native_wave10','r10_native_wave25','--workers','2')
d=json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']
for name in ['r10_student_native','r10_student_direct_wave10','r10_native_wave10']:
 call(C,'evaluate_fidelity.py','--dataset',d,'--output',str(R/'runs'/name))
call(G,'quality_proxy.py','r10_student_direct_wave10','r10_native_wave10','--stride','1')
