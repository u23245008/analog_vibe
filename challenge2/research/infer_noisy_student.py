import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""Inference for Noisy-only adapted checkpoints, after the training run ends."""
from pathlib import Path
import sys
R=Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import argparse,json,time,hashlib
import numpy as np
import soundfile as sf
import torch
from external.zipenhancer.core import ZipEnhancer,AttrDict,mag_pha_stft,mag_pha_istft
from train_noisy_remix import enable_stable_activations
def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);a=p.parse_args();assert a.noisy.name=='noisy' and a.noisy.parent.name=='validation'
 root=R/'noisy_selftrain';manifest=json.loads((root/'training_manifest.json').read_text());assert manifest['completed'] and manifest['provided_clean_used'] is False and manifest['validation_audio_used'] is False
 files=sorted(a.noisy.glob('*.wav'));assert len(files)==164;torch.set_num_threads(4);enable_stable_activations();model=ZipEnhancer(AttrDict(manifest['model_config'])).to('xpu').eval()
 for step in [64,128]:
  weight=root/'checkpoints'/f'step{step}.pt';ck=torch.load(weight,map_location='cpu',weights_only=True);assert ck['provided_clean_used'] is False;model.load_state_dict(ck['model'],strict=True)
  out=R/'runs'/f'noisy_student_{step}';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();start=time.time()
  with torch.inference_mode():
   for i,file in enumerate(files):
    x,sr=sf.read(file,dtype='float32');assert sr==16000 and x.ndim==1;t=torch.from_numpy(x[None]).to('xpu');norm=(len(x)/t.square().sum().clamp_min(1e-10)).sqrt();m,p,_=mag_pha_stft(t*norm,400,100,400,compress_factor=.3);pred=model(m,p);y=(mag_pha_istft(pred[0],pred[1],400,100,400,compress_factor=.3)/norm)[0].cpu().numpy()[:len(x)];assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/file.name,np.clip(y,-1,1-1/32768),sr,subtype='PCM_16')
    if i==0 or (i+1)%40==0:print(json.dumps({'step_checkpoint':step,'done':i+1,'seconds':time.time()-start}),flush=True)
  for file in files:
   src=sf.info(file);dst=sf.info(out/file.name);assert (src.frames,src.channels,src.samplerate)==(dst.frames,dst.channels,dst.samplerate)
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'provided_clean_used_in_training':False,'input_files':[f.name for f in files],'model':'Noisy-only adapted ZipEnhancer','training_method':manifest['method'],'checkpoint_step':step,'checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'parameters_strictly_loaded':True},indent=2));print(out.name+' complete',flush=True)
if __name__=='__main__':main()
