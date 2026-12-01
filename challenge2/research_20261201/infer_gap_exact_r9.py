"""Public GAP predictor with exact ISTFT length and optional Noisy context."""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from infer_student_r8 import install_exact_istft_length
import argparse,json,time,hashlib,torch,numpy as np,soundfile as sf

def main():
 p=argparse.ArgumentParser();p.add_argument('--padding',type=int,default=0);p.add_argument('--tag',default='r9_gap_exact');a=p.parse_args();assert 0<=a.padding<=8000 and a.tag.startswith('r9_') and '/' not in a.tag
 data=__import__('pathlib').Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root'])/'validation/noisy';names=sorted(f.name for f in data.glob('*.wav'));assert len(names)==164
 bridge();torch.set_num_threads(4)
 from models.predictor.tfgridnet import TFGridNet
 install_exact_istft_length(TFGridNet);strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'Predictor.pt').to('xpu').eval()
 out=R/'runs'/a.tag;out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();start=time.time();base='r6_band_50_25_10'
 with torch.inference_mode():
  for i,n in enumerate(names):
   x,sr=sf.read(data/n,dtype='float32');b,bsr=sf.read(R/'runs'/base/n,dtype='float32');assert sr==bsr==16000 and x.shape==b.shape==(48000,)
   padded=np.pad(x,(a.padding,a.padding),mode='reflect') if a.padding else x
   y=model(torch.from_numpy(padded[None]).to('xpu'),sr=sr)[0].cpu().numpy()[a.padding:a.padding+len(x)];assert y.shape==x.shape and np.isfinite(y).all()
   y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/n,y,sr,subtype='PCM_16')
   if i==0 or (i+1)%16==0 or i+1==len(names):print(json.dumps({'candidate':a.tag,'done':i+1,'seconds':time.time()-start}),flush=True)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base],'parents_use':'Noisy-derived RMS only','model':'Public GAP Predictor, no provided-data learning','checkpoint_sha256':hashlib.sha256((W/'Predictor.pt').read_bytes()).hexdigest(),'strict_state_load':True,'istft_length_explicitly_restored':True,'reflection_padding_samples':a.padding,'reference_gain_or_time_fitted':False,'Noisy_derived_baseline_rms_preserved':True,'seconds':time.time()-start},indent=2))
if __name__=='__main__':main()
