import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""Finish the Vocos copy-synthesis experiment from saved baseline outputs.
No supplied Clean or answer implementation is accessed. Numerical scoring is separate.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'model_env/Lib/site-packages'))
import argparse,json,hashlib,time
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import torch
from vocos import Vocos

def main():
 p=argparse.ArgumentParser();p.add_argument('--device',default='xpu');p.add_argument('--limit',type=int,default=0);a=p.parse_args()
 parent=ROOT/'runs/pcs_25_dpdf_mix10';meta=json.loads((parent/'inference_complete.json').read_text());assert meta['complete'] and meta['provided_clean_used_in_inference'] is False
 names=sorted(meta['input_files']);assert len(names)==164
 checkpoint=ROOT/'external/checkpoints/Vocos24k';weight=checkpoint/'pytorch_model.bin';model=Vocos.from_hparams(str(checkpoint/'config.yaml'));model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True);model.to(a.device).eval();torch.set_num_threads(4)
 out=ROOT/'runs/vocos_resynthesis';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 selected=names[:a.limit] if a.limit else names;start=time.time()
 with torch.inference_mode():
  for i,name in enumerate(selected):
   x,sr=sf.read(parent/name,dtype='float32');assert sr==16000 and x.ndim==1 and np.isfinite(x).all()
   x24=resample_poly(x,3,2).astype(np.float32);context=1024;right=context+(-(len(x24)+2*context))%256
   padded=np.pad(x24,(context,right),mode='reflect');synth=model(torch.from_numpy(padded[None]).to(a.device))[0].cpu().numpy()
   assert len(synth)>=context+len(x24)
   y=resample_poly(synth[context:context+len(x24)],2,3)[:len(x)]
   assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/name,np.clip(y,-1,1-1/32768),sr,subtype='PCM_16')
   if i==0 or (i+1)%20==0 or i+1==len(selected):print(json.dumps({'done':i+1,'total':len(selected),'seconds':time.time()-start}),flush=True)
 if not a.limit:
  for name in names:
   source=sf.info(parent/name);dest=sf.info(out/name);assert (source.frames,source.channels,source.samplerate)==(dest.frames,dest.channels,dest.samplerate)
  record={'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parent':'pcs_25_dpdf_mix10','method':'Vocos mel-24khz copy-synthesis, resampled back to 16kHz','external_source':json.loads((checkpoint/'source.json').read_text()),'checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'device':a.device,'fixed_context_samples_24khz':context,'reference_gain_or_time_fitting':False,'seconds':time.time()-start}
  (out/'inference_complete.json').write_text(json.dumps(record,indent=2))
if __name__=='__main__':main()
