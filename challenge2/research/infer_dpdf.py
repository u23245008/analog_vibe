import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""External DPDFNet-8, supplied Noisy WAVs only. No CSV/Clean reads."""
from pathlib import Path
import sys
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import argparse,json,time,hashlib
import numpy as np
import soundfile as sf
from huggingface_hub import HfApi,hf_hub_download
from dpdfnet.api import _enhance_with_runtime
from dpdfnet.onnx_backend import build_runtime_model
def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);a=p.parse_args();assert a.noisy.name=='noisy'
 repo='Ceva-IP/DPDFNet';revision='dd6818d00f50c836fed43a6243ebe49116de5964'
 checkpoint=Path(hf_hub_download(repo_id=repo,revision=revision,filename='onnx/dpdfnet8.onnx',local_dir=R/'external/checkpoints/DPDFNet'))
 provenance={'repo':repo,'revision':revision,'package':'dpdfnet 0.6.0','sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest()};(R/'external/checkpoints/DPDFNet/source.json').write_text(json.dumps(provenance,indent=2))
 runtime=build_runtime_model(checkpoint);files=sorted(a.noisy.glob('*.wav'));assert len(files)==164;out=R/'runs/dpdf8';out.mkdir(exist_ok=True);started=time.time()
 for i,file in enumerate(files):
  x,sr=sf.read(file,dtype='float32');assert sr==16000 and x.ndim==1
  y=_enhance_with_runtime(x,sr,runtime=runtime,model_sample_rate=16000,attn_limit_db=None)
  assert x.shape==y.shape and np.isfinite(y).all();sf.write(out/file.name,np.clip(y,-1,1-1/32768),sr,subtype='PCM_16')
  if i==0 or (i+1)%20==0:print(json.dumps({'done':i+1,'seconds':time.time()-started}),flush=True)
 for file in files:
  src=sf.info(file);dst=sf.info(out/file.name);assert (src.frames,src.channels,src.samplerate)==(dst.frames,dst.channels,dst.samplerate)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'model':'DPDFNet8','external_source':provenance,'seconds':time.time()-started},indent=2));print('DPDFNet complete',flush=True)
if __name__=='__main__':main()
