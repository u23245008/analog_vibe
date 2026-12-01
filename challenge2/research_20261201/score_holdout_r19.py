"""Isolated post-output numerical scorer. Only this benchmark process reads Clean."""
import sys
from pathlib import Path
import json,csv
import numpy as np,soundfile as sf
from pesq import pesq
R=Path(__file__).resolve().parent;root=R/'noisy_adaptation_r19/heldout';done=json.loads((root/'all_outputs_complete.json').read_text());assert done['complete'] and not done['provided_clean_used'];selection=json.loads((root/'selection.json').read_text());names=set(selection['files']);assert len(names)==48
for model in done['models']:
 meta=json.loads((root/model/'inference_complete.json').read_text());assert meta['complete'] and not meta['provided_clean_used_in_inference'] and {p.name for p in (root/model).glob('*.wav')}==names
# No reference waveform is accessed before both 48-file output sets exist.
data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);rows={Path(r['noisy_path']).name:r for r in csv.DictReader((data/'train/samples.csv').open(encoding='utf-8-sig'))};results={}
for model in done['models']:
 scores=[]
 for name in sorted(names):
  path=(data/rows[name]['clean_path']).resolve();assert path.is_relative_to((data/'train/clean').resolve());ref,sr=sf.read(path,dtype='float32');out,osr=sf.read(root/model/name,dtype='float32');assert sr==osr==16000 and ref.shape==out.shape==(48000,);r=ref.astype('float64');y=out.astype('float64');scores.append({'file':name,'group':selection['groups'][name],'pesq_wb':float(pesq(16000,ref,out,'wb')),'snr_db':float(10*np.log10((np.sum(r*r)+1e-20)/(np.sum((r-y)**2)+1e-20)))})
 summary={'files':len(scores),'mean_pesq_wb':float(np.mean([x['pesq_wb'] for x in scores])),'mean_snr_db':float(np.mean([x['snr_db'] for x in scores])),'groups':{g:{'files':sum(x['group']==g for x in scores),'mean_pesq_wb':float(np.mean([x['pesq_wb'] for x in scores if x['group']==g])),'mean_snr_db':float(np.mean([x['snr_db'] for x in scores if x['group']==g]))} for g in sorted(set(selection['groups'].values()))},'provided_clean_use':'Numerical scoring only after both complete output sets','reference_gain_or_time_fitted':False,'excluded_files':0};(root/model/'evaluation.json').write_text(json.dumps(summary,indent=2));(root/model/'per_file_scores.json').write_text(json.dumps(scores,indent=2));results[model]=summary;print(json.dumps({'model':model,**summary}),flush=True)
(root/'comparison.json').write_text(json.dumps({'complete':True,'results':results,'scope':selection['scope']},indent=2))
