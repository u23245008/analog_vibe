import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
"""Independent POST-result numeric fidelity scoring. No waveform is exported.
Provided Clean is used only here for numeric STOI/active-error diagnostics.
No gain/delay fitting, parameter learning or inference takes place.
"""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'model_env/Lib/site-packages'))
import argparse,csv,json
import numpy as np
import soundfile as sf
from pystoi import stoi
def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 meta=json.loads((a.output/'inference_complete.json').read_text());evaluation=json.loads((a.output/'evaluation.json').read_text())
 assert meta['complete'] and meta['provided_clean_used_in_inference'] is False and evaluation['files']==164 and evaluation['all_io_checks_passed']
 rows=list(csv.DictReader((a.dataset/'validation/samples.csv').open(encoding='utf-8-sig')));assert len(rows)==164
 expected={Path(row['noisy_path']).name for row in rows};assert expected==set(meta['input_files'])=={p.name for p in a.output.glob('*.wav')}
 results=[]
 for row in rows:
  name=Path(row['noisy_path']).name;reference_path=(a.dataset/row['clean_path']).resolve();assert reference_path.is_relative_to((a.dataset/'validation/clean').resolve())
  ref,sr=sf.read(reference_path,dtype='float64');out,osr=sf.read(a.output/name,dtype='float64');assert sr==osr==16000 and ref.shape==out.shape and ref.ndim==1
  # Reference-derived activity is local to this scorer; never exported or reused for processing.
  block=320;frames=(len(ref)+block-1)//block;r=np.pad(ref,(0,frames*block-len(ref))).reshape(frames,block)
  rms=np.sqrt(np.mean(r*r,axis=1));active=np.repeat(rms>=max(float(rms.max())*10**(-35/20),1e-4),block)[:len(ref)]
  entry={'file':name,'stoi':float(stoi(ref,out,16000,extended=False))}
  if active.any():
   rp=np.mean(ref[active]**2);op=np.mean(out[active]**2);err=np.mean((ref[active]-out[active])**2)
   entry['active_error_snr_db']=float(10*np.log10((rp+1e-20)/(err+1e-20)));entry['active_level_difference_db']=float(10*np.log10((op+1e-20)/(rp+1e-20)))
  if (~active).sum()>=960:entry['inactive_output_level_dbfs']=float(10*np.log10(np.mean(out[~active]**2)+1e-20))
  results.append(entry)
 summary={'files':164,'mean_stoi':float(np.mean([r['stoi'] for r in results])),'mean_active_error_snr_db':float(np.mean([r['active_error_snr_db'] for r in results if 'active_error_snr_db' in r])),'mean_active_level_difference_db':float(np.mean([r['active_level_difference_db'] for r in results if 'active_level_difference_db' in r])),'mean_abs_active_level_difference_db':float(np.mean([abs(r['active_level_difference_db']) for r in results if 'active_level_difference_db' in r])),'inactive_eligible_files':sum('inactive_output_level_dbfs' in r for r in results),'mean_inactive_output_level_dbfs':float(np.mean([r['inactive_output_level_dbfs'] for r in results if 'inactive_output_level_dbfs' in r])),'provided_clean_use':'Numerical post-result evaluation only in isolated scorer; activity masks not retained','gain_or_delay_fitted':False,'activity_definition':'20ms Clean RMS above max(-35dB relative to peak frame, 1e-4); used only to calculate diagnostics'}
 (a.output/'fidelity_scores.json').write_text(json.dumps({'summary':summary,'per_file':results},indent=2));print(json.dumps({'candidate':a.output.name,**summary}),flush=True)
if __name__=='__main__':main()
