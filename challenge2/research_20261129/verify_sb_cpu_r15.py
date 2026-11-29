"""Independent CPU versus XPU public-model check on the Train Noisy smoke only."""
import sys
from sb_runtime_r15 import Runtime,R
import json,time,numpy as np,soundfile as sf
m=json.loads((R/'research_r15/smoke.json').read_text());assert not m['provided_clean_used']
x,sr=sf.read(m['input'],dtype='float32');gpu,gsr=sf.read(R/'research_r15/train_noisy_initial.wav',dtype='float32');assert sr==gsr==16000
start=time.time();cpu=Runtime('cpu').run(x,initial=True);relative=float(np.linalg.norm(cpu-gpu)/(np.linalg.norm(cpu)+1e-12));result={'complete':True,'provided_clean_used':False,'input':m['input'],'max_absolute_difference':float(abs(cpu-gpu).max()),'relative_l2_difference':relative,'seconds':time.time()-start,'fp32_cpu_xpu_agreement':relative<.005};assert result['fp32_cpu_xpu_agreement'],result
(R/'research_r15/cpu_parity.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
