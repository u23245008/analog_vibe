"""Output-only speech quality guard. No scores or provided labels imported."""
import sys
from pathlib import Path
import json,argparse,shutil
import numpy as np,soundfile as sf
R=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser();p.add_argument('--candidate',default='r40_loco_delta_envelope50');p.add_argument('--base',default='r11_joint_r11');p.add_argument('--tag',default='r50_quality_guard');a=p.parse_args();assert all(Path(n).name==n for n in [a.candidate,a.base,a.tag]);metadata=[json.loads((R/'runs'/n/'inference_complete.json').read_text()) for n in [a.base,a.candidate]];assert all(m['complete'] and not m['provided_clean_used_in_inference'] for m in metadata);names=sorted(metadata[0]['input_files']);assert set(names)==set(metadata[1]['input_files']) and len(names)==164
 estimates=[json.loads((R/'runs'/n/'quality_proxy_stride1.json').read_text()) for n in [a.base,a.candidate]];assert all(not e['summary']['provided_clean_used'] and e['summary']['files']==164 for e in estimates);quality=[{r['file']:r for r in e['per_file']} for e in estimates];assert all(set(q)==set(names) for q in quality);settings=[.05,.1,.2];diagnostics=[]
 for width in settings:
  folder=R/'runs'/f'{a.tag}_w{int(width*100)}';folder.mkdir(exist_ok=True);assert not (folder/'inference_complete.json').exists()
 for n in names:
  qb,qc=[q[n] for q in quality];loss=max(qb['SIG']-qc['SIG']-.02,0.);combined=max(qb['OVRL']-qc['OVRL']-.03,0.);x,sr=sf.read(R/'runs'/a.base/n,dtype='float32');c,csr=sf.read(R/'runs'/a.candidate/n,dtype='float32');assert sr==csr==16000 and x.shape==c.shape==(48000,)
  for width in settings:
   weight=float(np.clip(1-max(loss,combined)/width,0,1));out=R/'runs'/f'{a.tag}_w{int(width*100)}'/n
   if weight==1.:shutil.copyfile(R/'runs'/a.candidate/n,out)
   elif weight==0.:shutil.copyfile(R/'runs'/a.base/n,out)
   else:
    y=(1-weight)*x+weight*c;y*=np.sqrt((np.mean(c.astype('float64')**2)+1e-20)/(np.mean(y.astype('float64')**2)+1e-20));y*=min(1.,.999/max(float(abs(y).max()),1e-12));sf.write(out,y,sr,subtype='PCM_16')
   diagnostics.append({'file':n,'width':width,'candidate_weight':weight,'signal_quality_estimate_drop':qb['SIG']-qc['SIG'],'overall_quality_estimate_drop':qb['OVRL']-qc['OVRL']})
 for width in settings:
  tag=f'{a.tag}_w{int(width*100)}';(R/'runs'/tag/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[a.base,a.candidate],'selection_features':'Output-only external DNSMOS SIG and OVRL, never PESQ/SNR/reference waveforms','rule':'Crossfade to baseline if estimated speech quality drops more than .02 or overall quality more than .03','transition_width':width,'fixed_global_recipe':True,'per_file_reference_metric_oracle':False,'reference_gain_or_time_fitted':False,'human_quality_guaranteed':False},indent=2));print(tag,flush=True)
 root=R/'research_r50';root.mkdir(exist_ok=True);(root/(a.tag+'_diagnostics.json')).write_text(json.dumps(diagnostics,indent=2))
if __name__=='__main__':main()
