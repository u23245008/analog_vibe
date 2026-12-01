"""MambAttention public DNS weights; Noisy-only independent runner."""
import sys
from pathlib import Path
import sys
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import argparse,json,time,hashlib,subprocess
import torch,yaml,numpy as np,soundfile as sf
from external.MambAttention.models.generator import MambAttention
from external.MambAttention.models.stfts import mag_phase_stft,mag_phase_istft
from external.SEMamba.models.portable_mamba import verify_scan

def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);p.add_argument('--device',default='xpu');p.add_argument('--corpus',choices=['dns','vbdex'],default='dns');p.add_argument('--limit',type=int,default=0);a=p.parse_args()
 assert a.noisy.name=='noisy';torch.set_num_threads(4);torch.manual_seed(4321);print('portable scan error',verify_scan(),flush=True)
 folder=R/'external/MambAttention/checkpoints';cfg=yaml.safe_load((folder/'MambAttention_seed3441_VB-DemandEx.yaml').read_text());w=folder/('seed4321_DNS.pth' if a.corpus=='dns' else 'seed3441.pth');model=MambAttention(cfg);ck=torch.load(w,map_location='cpu',weights_only=True);model.load_state_dict(ck['generator'],strict=True);model.to(a.device).eval()
 files=sorted(a.noisy.glob('*.wav'));assert len(files)==164;out=R/('runs/mambattention_'+a.corpus);out.mkdir(exist_ok=True);start=time.time();h=cfg['stft_cfg'];comp=cfg['model_cfg']['compress_factor']
 with torch.inference_mode():
  for i,f in enumerate(files[:a.limit] if a.limit else files):
   x,sr=sf.read(f,dtype='float32');assert sr==16000 and x.ndim==1;y=torch.from_numpy(x[None]).to(a.device);norm=(y.shape[-1]/y.square().sum().clamp_min(1e-12)).sqrt();y=y*norm
   m,p,_=mag_phase_stft(y,h['n_fft'],h['hop_size'],h['win_size'],compress_factor=comp);m,p,_=model(m,p);v=mag_phase_istft(m,p,h['n_fft'],h['hop_size'],h['win_size'],compress_factor=comp)[0]/norm
   v=v.cpu().numpy();v=np.pad(v,(0,max(0,len(x)-len(v))))[:len(x)];assert np.isfinite(v).all();sf.write(out/f.name,np.clip(v,-1,1-1/32768),sr,subtype='PCM_16')
   if i==0 or (i+1)%20==0 or i+1==len(files):print(json.dumps({'done':i+1,'seconds':round(time.time()-start,2)}),flush=True)
 if not a.limit:
  for f in files:
   s=sf.info(f);d=sf.info(out/f.name);assert (s.frames,s.channels,s.samplerate)==(d.frames,d.channels,d.samplerate)
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'model':'MambAttention '+a.corpus,'checkpoint_sha256':hashlib.sha256(w.read_bytes()).hexdigest(),'source_repo':'https://github.com/NikolaiKyhne/MambAttention','source_revision':subprocess.check_output(['git','-C',str(folder.parent),'rev-parse','HEAD'],text=True).strip(),'seconds':time.time()-start},indent=2))
if __name__=='__main__':main()
