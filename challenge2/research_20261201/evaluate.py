"""Separate evaluator. Provided Clean is opened only after all inference outputs exist."""
import sys
import argparse,csv,json
from pathlib import Path
import numpy as np
import soundfile as sf
from pesq import pesq

def main():
 p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 marker=a.output/'inference_complete.json'
 if not marker.exists():raise RuntimeError('Inference is not marked complete; references must not be opened')
 meta=json.loads(marker.read_text(encoding='utf-8-sig'));assert meta['complete'] and meta['provided_clean_used_in_inference'] is False
 rows=list(csv.DictReader((a.dataset/'validation/samples.csv').open(encoding='utf-8-sig')))
 expected={Path(r['noisy_path']).name for r in rows};actual={p.name for p in a.output.glob('*.wav')}
 assert len(rows)==164 and expected==actual and set(meta['input_files'])==expected
 # No Clean waveform is accessed above this point.
 results=[]
 for row in rows:
  name=Path(row['noisy_path']).name;noisy_path=(a.dataset/row['noisy_path']).resolve();reference_path=(a.dataset/row['clean_path']).resolve()
  assert noisy_path.is_relative_to((a.dataset/'validation/noisy').resolve()) and reference_path.is_relative_to((a.dataset/'validation/clean').resolve())
  info=sf.info(noisy_path);out,sr=sf.read(a.output/name,dtype='float32');ref,rs=sf.read(reference_path,dtype='float32')
  assert info.samplerate==sr==rs==16000 and info.channels==1 and out.ndim==ref.ndim==1 and len(out)==len(ref)==info.frames and np.isfinite(out).all()
  value=float(pesq(16000,ref,out,'wb'));r=ref.astype(np.float64);e=out.astype(np.float64);snr=float(10*np.log10((np.dot(r,r)+1e-20)/(np.dot(r-e,r-e)+1e-20)))
  results.append({'file':name,'pesq_wb':value,'snr_db':snr})
 summary={'files':len(results),'mean_pesq_wb':float(np.mean([r['pesq_wb'] for r in results])),'mean_snr_db':float(np.mean([r['snr_db'] for r in results])),'all_io_checks_passed':True,'excluded_files':0,'reference_gain_or_time_fitted':False,'reference_use':'Numerical scoring only in this separate process, after all output WAVs were saved'}
 (a.output/'per_file_scores.json').write_text(json.dumps(results,indent=2));(a.output/'evaluation.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
