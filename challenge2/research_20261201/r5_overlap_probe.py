"""Detect shared speech content between adjacent Noisy-derived segments.
This diagnostic never opens supplied references or evaluation metrics.
"""
import sys
from pathlib import Path
import sys,json,re
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R/'model_env/Lib/site-packages'))
import numpy as np,soundfile as sf
from scipy.signal import correlate,butter,sosfiltfilt
def main():
 parent=R/'runs/r4_loco_tta';m=json.loads((parent/'inference_complete.json').read_text());assert m['complete'] and m['provided_clean_used_in_inference'] is False
 names=sorted(m['input_files']);groups={};sos=butter(3,[120,4000],btype='bandpass',fs=16000,output='sos')
 for name in names:
  match=re.match(r'(.+)_seg(\d+)_noisy\.wav$',name)
  if match:groups.setdefault(match.group(1),[]).append((int(match.group(2)),name))
 rows=[]
 for group,entries in groups.items():
  entries.sort();waves={n:sosfiltfilt(sos,sf.read(parent/n,dtype='float32')[0]) for _,n in entries}
  for (k,old),(j,new) in zip(entries,entries[1:]):
   if j!=k+1:continue
   x=waves[old];y=waves[new];assert len(x)==len(y)==48000
   N=len(x);lags=np.arange(800,N-8000+1);dot=correlate(x,y,mode='full',method='fft')[N-1+lags]
   px=np.r_[0.,np.cumsum(x*x)];py=np.r_[0.,np.cumsum(y*y)]
   corr=dot/np.sqrt((px[N]-px[lags])*py[N-lags]+1e-20);q=int(np.argmax(np.abs(corr)));lag=int(lags[q])
   rows.append({'group':group,'first':old,'second':new,'lag_samples':lag,'overlap_seconds':(N-lag)/16000.,'correlation':float(corr[q])})
 rows.sort(key=lambda r:abs(r['correlation']),reverse=True)
 out={'provided_clean_used':False,'source':'Only completed Noisy-derived r4_loco_tta','minimum_overlap_seconds':.5,'pairs':rows,'strong_pairs_above_08':sum(abs(r['correlation'])>.8 for r in rows)}
 (R/'noisy_only_cache/overlap_probe_r5.json').write_text(json.dumps(out,indent=2));print(json.dumps({'pairs':len(rows),'strong_pairs':out['strong_pairs_above_08'],'top':rows[:8]},indent=2))
if __name__=='__main__':main()
