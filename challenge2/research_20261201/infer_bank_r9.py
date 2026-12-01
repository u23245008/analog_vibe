"""Public predictor on coherent-noise-conditioned inputs; no reference audio."""
import sys
from infer_gap_r6 import R,W,bridge,strict_constructor
from infer_student_r8 import install_exact_istft_length
import json,time,shutil,argparse,torch,numpy as np,soundfile as sf

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--coverage',action='store_true');parser.add_argument('--strong',action='store_true');parser.add_argument('--consensus',action='store_true');args=parser.parse_args();assert sum([args.coverage,args.strong,args.consensus])<=1;prefix='r9consensus' if args.consensus else ('r9strong' if args.strong else ('r9coverage' if args.coverage else 'r9'))
 source=R/'runs'/(f'{prefix}_trainbank_input' if (args.strong or args.consensus) else f'{prefix}_trainbank_input85');meta=json.loads((source/'inference_complete.json').read_text());assert meta['complete'] and not meta['provided_clean_used_in_inference'];eligible=set(meta['eligible_files']);names=meta['input_files'];assert len(names)==164 and eligible<=set(names)
 base=R/'runs'/('r9strong_gap_trainbank_tf85' if args.consensus else ('r9_gap_trainbank_tf85_wave25' if args.strong else 'r8_gap_trainbank_wave25'));bm=json.loads((base/'inference_complete.json').read_text());assert bm['complete'] and not bm['provided_clean_used_in_inference'];out=R/'runs'/f'{prefix}_gap_trainbank_tf85';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists();bridge();torch.set_num_threads(4)
 from models.predictor.tfgridnet import TFGridNet
 install_exact_istft_length(TFGridNet);strict_constructor(TFGridNet);model=TFGridNet.from_pretrained(W/'Predictor.pt').to('xpu').eval();start=time.time();done=0
 with torch.inference_mode():
  for n in names:
   if n not in eligible:shutil.copyfile(base/n,out/n);continue
   x,sr=sf.read(source/n,dtype='float32');b,bsr=sf.read(base/n,dtype='float32');assert sr==bsr==16000 and x.shape==b.shape==(48000,)
   y=model(torch.from_numpy(x[None]).to('xpu'),sr=sr)[0].cpu().numpy();assert y.shape==x.shape and np.isfinite(y).all();y*=np.sqrt((np.mean(b.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out/n,y,sr,subtype='PCM_16');done+=1
   if done==1 or done%16==0:print(json.dumps({'candidate':out.name,'processed_eligible':done,'eligible':len(eligible),'seconds':time.time()-start}),flush=True)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[source.name,base.name],'eligible_files':sorted(eligible),'eligibility':'Noisy-only multi-reference consensus confidence' if args.consensus else ('Noisy residual waveform match to different-speaker Train-Noisy residual, correlation >= '+('.9' if args.strong else '.55')),'unmatched_fallback':'Exact globally fixed completed baseline, no filewise oracle selection','model':'Public GAP Predictor, exact ISTFT length','strict_state_load':True,'Noisy_derived_baseline_rms_preserved':True,'reference_gain_or_time_fitted':False,'coverage_frontend':args.coverage,'strong_frontend':args.strong,'consensus_frontend':args.consensus,'seconds':time.time()-start},indent=2))
if __name__=='__main__':main()
