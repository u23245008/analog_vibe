import sys
from pathlib import Path
import sys,json
from concurrent.futures import ThreadPoolExecutor
r=Path.cwd();sys.path.insert(0,str(r/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from dpdfnet.api import _enhance_with_runtime
from dpdfnet.onnx_backend import build_runtime_model
root=r/'noisy_only_cache/train_noise_bank_r9';old=json.loads((r/'noisy_adaptation_r7/teacher_manifest.json').read_text());excluded=set(old['input_files']);names=[p.name for p in sorted((root/'residuals').glob('*.wav')) if p.name not in excluded][:2];assert len(names)==2
runtime=build_runtime_model(r/'external/checkpoints/DPDFNet/onnx/dpdfnet8.onnx');data=Path(json.loads((r/'DATA_POLICY.json').read_text())['dataset_root'])/'train/noisy';inputs=[sf.read(data/n,dtype='float32')[0] for n in names]
def run(x):return x-_enhance_with_runtime(x,16000,runtime=runtime,model_sample_rate=16000,attn_limit_db=None)
with ThreadPoolExecutor(max_workers=2) as pool:parallel=list(pool.map(run,inputs))
errors=[]
for n,x,z in zip(names,inputs,parallel):
 serial=run(x);cache=sf.read(root/'residuals'/n,dtype='float32')[0];errors.append({'file':n,'parallel_vs_serial_max_error':float(abs(z-serial).max()),'cached_vs_serial_max_error':float(abs(cache-serial).max())})
assert all(max(v['parallel_vs_serial_max_error'],v['cached_vs_serial_max_error'])<1e-6 for v in errors)
j={'passed':True,'provided_clean_used':False,'input_kind':'Train Noisy only','separate_recurrent_state_per_call':True,'checks':errors};(root/'parallel_state_audit.json').write_text(json.dumps(j,indent=2));print(json.dumps(j))
