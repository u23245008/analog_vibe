"""Protect voice coherent across independent frozen models; no labels or scores."""
import sys
from pathlib import Path
import json,shutil
import numpy as np,soundfile as sf
from scipy.signal import stft,istft
from scipy.ndimage import gaussian_filter
R=Path(__file__).resolve().parent
def main():
 parents=['r11_joint_r11','r40_loco_delta_envelope50','r9_gap_exact','r4_loco_dns'];metadata=[json.loads((R/'runs'/p/'inference_complete.json').read_text()) for p in parents];names=sorted(metadata[0]['input_files']);assert len(names)==164 and all(m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names) for m in metadata);floors=[.25,.5,.75];smooth=lambda x:gaussian_filter(x,(1.,3.));diagnostics=[]
 for floor in floors:
  out=R/'runs'/f'r52_consensus_f{int(floor*100)}';out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for n in names:
  waves=[sf.read(R/'runs'/p/n,dtype='float64') for p in parents];assert all(sr==16000 and x.shape==(48000,) for x,sr in waves);b,e,g,l=[x for x,sr in waves]
  if np.array_equal(b,e):
   for floor in floors:shutil.copyfile(R/'runs'/parents[1]/n,R/'runs'/f'r52_consensus_f{int(floor*100)}'/n)
   continue
  B,E,G,L=[stft(x,nperseg=512,noverlap=384)[2] for x in [b,e,g,l]];D=E-B;pg,pl,pd=[smooth(abs(z)**2) for z in [G,L,D]];coherence=np.clip(smooth((G*L.conj()).real)/np.sqrt(pg*pl+1e-20),0,1);ag=np.clip(-smooth((D*G.conj()).real)/np.sqrt(pd*pg+1e-20),0,1);al=np.clip(-smooth((D*L.conj()).real)/np.sqrt(pd*pl+1e-20),0,1);power_gate=np.clip(np.sqrt(pd/(pg+1e-20))/.2,0,1);protect=coherence**2*np.minimum(ag,al)**2*power_gate;diagnostics.append({'file':n,'mean_voice_protection':float(protect.mean())})
  for floor in floors:
   weight=1-(1-floor)*protect;y=istft(B+weight*D,nperseg=512,noverlap=384)[1][:48000];y*=np.sqrt((np.mean(e*e)+1e-20)/(np.mean(y*y)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));assert np.isfinite(y).all() and y.shape==e.shape;sf.write(R/'runs'/f'r52_consensus_f{int(floor*100)}'/n,y,16000,subtype='PCM_16')
 for floor in floors:
  tag=f'r52_consensus_f{int(floor*100)}';(R/'runs'/tag/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':parents,'method':'Reduce new processing only where its removed component is voice-coherent with both frozen GAP and LoCoformer estimates; preserve remaining new processing','expert_weight_floor':floor,'same_global_signal_rule_all_inputs':True,'reference_metric_oracle_used':False,'Noisy_derived_baseline_rms_preserved':True,'hard_band_cut':False},indent=2));print(tag,flush=True)
 root=R/'research_r52';root.mkdir(exist_ok=True);(root/'diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
if __name__=='__main__':main()
