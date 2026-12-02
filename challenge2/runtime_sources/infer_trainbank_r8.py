"""Public predictor after Train-Noisy-derived noise cancellation; no references."""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from infer_student_r8 import install_exact_istft_length
import json,time,shutil,torch,numpy as np,soundfile as sf

def main():
 source=R/'runs/r8_trainbank_input75';meta=json.loads((source/'inference_complete.json').read_text());assert meta['complete'] and not meta['provided_clean_used_in_inference']
 probe=json.loads((R/'noisy_only_cache/train_noise_bank_r8/probe.json').read_text())
 print('probe_keys',list(probe),flush=True)
 # Eligibility is recorded during cancellation, based only on input residual correlation.
 eligible=set(meta['eligible_files']);names=meta['input_files'];assert len(names)==164 and len(eligible)==99
 base=R/'runs/r6_band_50_25_10';out=R/'runs/r8_gap_trainbank';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 bridge();torch.set_num_threads(4)
 from models.predictor.tfgridnet import TFGridNet
 install_exact_istft_length(TFGridNet);strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'Predictor.pt').to('xpu').eval();started=time.time();done=0
 with torch.inference_mode():
  for n in names:
   if n not in eligible:shutil.copyfile(base/n,out/n);continue
   x,sr=sf.read(source/n,dtype='float32');b,bsr=sf.read(base/n,dtype='float32');assert sr==bsr==16000 and x.shape==b.shape==(48000,)
   y=model(torch.from_numpy(x[None]).to('xpu'),sr=sr)[0].cpu().numpy();assert y.shape==x.shape and np.isfinite(y).all()
   y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/n,y,sr,subtype='PCM_16');done+=1
   if done==1 or done%16==0:print(json.dumps({'candidate':out.name,'processed_eligible':done,'seconds':time.time()-started}),flush=True)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':['r8_trainbank_input75','r6_band_50_25_10'],'eligibility':'Noisy residual absolute correlation >= .55 to Train-Noisy-derived residual bank','eligible_files':sorted(eligible),'unmatched_fallback':'Exact preferred baseline','strict_state_load':True,'istft_length_explicitly_restored':True,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'seconds':time.time()-started},indent=2))
if __name__=='__main__':main()
