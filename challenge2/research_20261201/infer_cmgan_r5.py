"""Official CMGAN network/checkpoint; Noisy-only inference and cascade.
Modern complex STFT API is used with identical compression and native windows.
"""
import sys
from pathlib import Path
import sys,json,hashlib,time,argparse,subprocess
R=Path(__file__).resolve().parent;E=R/'external/CMGAN';sys.path.insert(0,str(R/'model_env/Lib/site-packages'));sys.path.insert(0,str(E/'src'))
import torch,numpy as np,soundfile as sf
from models.generator import TSCNet
from utils import power_compress,power_uncompress
def main():
 p=argparse.ArgumentParser();p.add_argument('--noisy',type=Path,required=True);a=p.parse_args();assert a.noisy.name=='noisy'
 torch.set_num_threads(4);torch.manual_seed(0);weight=E/'src/best_ckpt/ckpt';model=TSCNet(num_channel=64,num_features=201)
 model.load_state_dict(torch.load(weight,map_location='cpu',weights_only=True),strict=True);model.to('xpu').eval();window=torch.hamming_window(400,device='xpu')
 files=sorted(a.noisy.glob('*.wav'));assert len(files)==164
 for label,folder,parent in [('noisy',a.noisy,None),('best',R/'runs/r5_final_merge_envelope100','r5_final_merge_envelope100')]:
  if parent:
   m=json.loads((folder/'inference_complete.json').read_text());assert m['complete'] and m['provided_clean_used_in_inference'] is False
  out=R/'runs'/f'r5_cmgan_{label}';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();started=time.time()
  with torch.inference_mode():
   for i,f in enumerate(files):
    x,sr=sf.read(folder/f.name,dtype='float32');assert sr==16000 and x.ndim==1 and len(x)%100==0
    t=torch.from_numpy(x[None]).to('xpu');c=(t.shape[-1]/t.square().sum().clamp_min(1e-12)).sqrt();t=t*c
    S=torch.stft(t,400,hop_length=100,window=window,return_complex=True)
    compressed=power_compress(torch.view_as_real(S)).permute(0,1,3,2)
    re,im=model(compressed);re=re.permute(0,1,3,2);im=im.permute(0,1,3,2)
    spec=power_uncompress(re,im).squeeze(1).contiguous();spec=torch.view_as_complex(spec)
    y=(torch.istft(spec,400,hop_length=100,window=window,length=len(x))/c)[0].cpu().numpy()
    if parent:y*=np.sqrt((np.mean(x.astype(np.float64)**2)+1e-20)/(np.mean(y.astype(np.float64)**2)+1e-20))
    y*=min(1.,.999/max(float(np.abs(y).max()),1e-12));assert y.shape==x.shape and np.isfinite(y).all();sf.write(out/f.name,y,sr,subtype='PCM_16')
    if i==0 or (i+1)%20==0:print(json.dumps({'input':label,'done':i+1,'seconds':round(time.time()-started,1)}),flush=True)
  (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':[f.name for f in files],'parents':[parent] if parent else [],'source_url':'https://github.com/ruizhecao96/CMGAN','source_revision':subprocess.check_output(['git','-C',str(E),'rev-parse','HEAD'],text=True).strip(),'checkpoint_sha256':hashlib.sha256(weight.read_bytes()).hexdigest(),'strict_state_load':True,'config':{'n_fft':400,'hop':100,'window':'Hamming periodic','compress':.3,'channels':64},'input_normalization':'Official per-recording unit RMS; native inverse scaling','Noisy_derived_baseline_rms_preserved':bool(parent),'complex_api_change':'torch.view_as_real(STFT) and torch.view_as_complex(uncompress); no numerical formula change','seconds':time.time()-started},indent=2));print('COMPLETE '+out.name,flush=True)
if __name__=='__main__':main()
