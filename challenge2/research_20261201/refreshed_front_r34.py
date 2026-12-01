import sys
from common_blue_r17 import R,main
from sparse_reference_r29 import estimate
import argparse,json,hashlib
from common_instrumental_r20 import estimate_instrumental
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--mode',choices=['sparse','blue','instrumental'],required=True);a=p.parse_args();root=R/'noisy_only_cache/train_gap_native_r34';stage='sparse' if a.mode=='sparse' else 'trusted';m=json.loads((root/(stage+'_complete.json')).read_text());assert m['complete'] and not m['provided_clean_used'];kwargs={'probe_path':R/'research_r18/expanded_probe.json','voice_root':root/'voices','root_name':'research_r34','prefix':'r34_'+a.mode,'diagnostic_name':a.mode+'_diagnostics.json','top_threshold':.45 if stage=='sparse' else .6,'reference_threshold':.45 if stage=='sparse' else .35}
 if a.mode=='sparse':kwargs.update(estimator=estimate,excluded_files=set(json.loads((R/'runs/r18_expand_front100/inference_complete.json').read_text())['eligible_files']))
 elif a.mode=='instrumental':kwargs['estimator']=estimate_instrumental
 if a.mode!='sparse':
  route='r18_expand_front100' if a.mode=='blue' else 'r20_instrumental_front100';old=json.loads((R/'runs'/route/'inference_complete.json').read_text());kwargs['excluded_files']=set(old['input_files'])-set(old['eligible_files'])
 main(**kwargs)
 sources=json.loads((root/'sources.json').read_text());diag=json.loads((R/'research_r34'/kwargs['diagnostic_name']).read_text());used={n for row in diag['rows'] for n in row['reference_files'] if n in sources}
 for suffix in ['front75','front100','front115','delta25','delta50','delta75']:
  p=R/'runs'/(kwargs['prefix']+'_'+suffix)/'inference_complete.json';meta=json.loads(p.read_text());meta['reference_speech_override_source']='Frozen GAP native speech estimates from Train Noisy only';meta['override_stage']=stage;meta['overridden_voice_sha256']={n:sources[n]['voice_sha256'] for n in sorted(used)};meta['provided_clean_used_for_reference_estimation']=False;p.write_text(json.dumps(meta,indent=2))
