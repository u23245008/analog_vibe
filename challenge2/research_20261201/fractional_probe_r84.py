"""Check sub-sample Noisy-reference alignment; no reference waveform scoring."""
import sys
from pathlib import Path
import sys,json,time
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import butter,sosfiltfilt
def main():
 data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);bank=R/'noisy_only_cache/train_noise_bank_r9';bm=json.loads((bank/'complete.json').read_text());m=json.loads((R/'research_r18/expanded_probe.json').read_text());assert bm['complete'] and not bm['provided_clean_used'] and m['complete'] and not m['provided_clean_used'];sos=butter(3,[120,5500],btype='bandpass',fs=16000,output='sos');cache={};rows=[];started=time.time()
 for entry in m['rows']:
  n=entry['file'];x,sr=sf.read(data/'validation/noisy'/n,dtype='float64');g,gsr=sf.read(R/'runs/r9_gap_exact'/n,dtype='float64');assert sr==gsr==16000 and x.shape==g.shape==(48000,);u=sosfiltfilt(sos,x-g);u-=u.mean()
  for match in entry['matches']:
   if abs(match['correlation'])<.6:continue
   ref=match['reference']
   if ref not in cache:
    v,vsr=sf.read(bank/'residuals'/ref,dtype='float64');assert vsr==sr;v=sosfiltfilt(sos,v);cache[ref]=v-v.mean()
   v=cache[ref];lag=match['lag_samples'];corr=[]
   for offset in [-1,0,1]:
    l=lag+offset;lo=max(0,l);hi=min(48000,48000+l);sb=max(0,-l);a=u[lo:hi];b=v[sb:sb+hi-lo];corr.append(float(np.dot(a,b)/np.sqrt(np.dot(a,a)*np.dot(b,b)+1e-20)))
   vals=np.asarray(corr)*np.sign(corr[1]);den=vals[0]-2*vals[1]+vals[2];delta=float(np.clip(.5*(vals[0]-vals[2])/den,-.5,.5)) if den< -1e-8 else 0.;improvement=float(max(0,-.25*(vals[0]-vals[2])*delta));rows.append({'file':n,'reference':ref,'integer_lag':lag,'fractional_delta_samples':delta,'estimated_peak_correlation_improvement':improvement,'integer_correlation':abs(corr[1])})
 deltas=np.array([abs(r['fractional_delta_samples']) for r in rows]);gain=np.array([r['estimated_peak_correlation_improvement'] for r in rows]);j={'complete':True,'provided_clean_used':False,'audio_source':'Existing validation Noisy minus its frozen public prediction; existing Train-Noisy residual estimates','reference_PESQ_or_SNR_scores_used':False,'pairs':len(rows),'median_abs_fractional_delta':float(np.median(deltas)),'fraction_delta_gt_01_sample':float((deltas>.1).mean()),'mean_estimated_peak_correlation_improvement':float(gain.mean()),'maximum_estimated_peak_improvement':float(gain.max()),'not_an_actual_speech_quality_score':True,'rows':rows,'seconds':time.time()-started};root=R/'research_r84';root.mkdir(exist_ok=True);(root/'alignment_probe.json').write_text(json.dumps(j,indent=2));print(json.dumps({k:v for k,v in j.items() if k!='rows'}),flush=True)
if __name__=='__main__':main()
