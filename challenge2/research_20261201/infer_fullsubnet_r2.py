"""Public FullSubNet+ checkpoint, independent Noisy-only inference."""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'));sys.path.insert(0,str(R/'external/FullSubNet-plus'));sys.path.insert(0,str(R/'external/FullSubNet-plus/speech_enhance'))
import argparse,json,time,hashlib,tomllib,subprocess
import numpy as np,torch,soundfile as sf
from fullsubnet_plus.model.fullsubnet_plus import FullSubNet_Plus
from audio_zen.acoustics.mask import decompress_cIRM

def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=3);p.add_argument('--limit',type=int,default=0);a=p.parse_args();assert a.noisy.name=='noisy';torch.set_num_threads(a.threads);torch.manual_seed(0)
 cfg=tomllib.loads((R/'external/FullSubNet-plus/config/inference.toml').read_text());w=R/'external/checkpoints/FullSubNet-plus/best_model.tar'
 with torch.serialization.safe_globals([(np._core.multiarray.scalar,'numpy.core.multiarray.scalar'),np.dtype,type(np.dtype('float64'))]):ck=torch.load(w,map_location='cpu',weights_only=True)
 model=FullSubNet_Plus(**cfg['model']['args']);model.load_state_dict(ck['model'],strict=True);del ck;model.to(a.device).eval();files=sorted(a.noisy.glob('*.wav'));assert len(files)==164;out=R/'runs/r2_fullsubnet';out.mkdir(exist_ok=True);window=torch.hann_window(512,device=a.device);start=time.time()
 with torch.inference_mode():
  for i,f in enumerate(files[:a.limit] if a.limit else files):
   x,sr=sf.read(f,dtype='float32');assert sr==16000 and x.ndim==1;xt=torch.from_numpy(x[None]).to(a.device);S=torch.stft(xt,512,hop_length=256,win_length=512,window=window,return_complex=True)
   pred=model(S.abs().unsqueeze(1),S.real.unsqueeze(1),S.imag.unsqueeze(1));mask=decompress_cIRM(pred.permute(0,2,3,1));Z=S*torch.complex(mask[...,0],mask[...,1]);y=torch.istft(Z,512,hop_length=256,win_length=512,window=window,length=len(x))[0].cpu().numpy();assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/f.name,np.clip(y,-1,1-1/32768),sr,subtype='PCM_16')
   if i==0 or (i+1)%20==0 or i+1==len(files):print(json.dumps({'done':i+1,'seconds':round(time.time()-start,2)}),flush=True)
 if not a.limit:
  for f in files:
   s=sf.info(f);d=sf.info(out/f.name);assert (s.frames,s.channels,s.samplerate)==(d.frames,d.channels,d.samplerate)
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'model':'FullSubNet+ official TSSE/TCN checkpoint','checkpoint_sha256':hashlib.sha256(w.read_bytes()).hexdigest(),'source':json.loads((w.parent/'source.json').read_text()),'source_revision':subprocess.check_output(['git','-C',str(R/'external/FullSubNet-plus'),'rev-parse','HEAD'],text=True).strip(),'device':a.device,'seconds':time.time()-start},indent=2))
if __name__=='__main__':main()
