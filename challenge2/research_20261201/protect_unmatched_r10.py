"""Protect unmatched inputs with the original baseline; eligibility comes from Noisy-only matching."""
import sys
from pathlib import Path
import argparse,json,shutil
R=Path(__file__).resolve().parent;p=argparse.ArgumentParser();p.add_argument('candidates',nargs='+');a=p.parse_args();base='r9_consensus_decoupled_a25_p100';b=json.loads((R/'runs'/base/'inference_complete.json').read_text());match=json.loads((R/'runs/r9consensus_trainbank_input/inference_complete.json').read_text());assert b['complete'] and match['complete'] and not b['provided_clean_used_in_inference'] and not match['provided_clean_used_in_inference'];names=b['input_files'];eligible=set(match['eligible_files']);assert set(names)==set(match['input_files']) and len(names)==164
for candidate in a.candidates:
 assert Path(candidate).name==candidate
 m=json.loads((R/'runs'/candidate/'inference_complete.json').read_text());assert m['complete'] and not m['provided_clean_used_in_inference'] and set(m['input_files'])==set(names);out=R/'runs'/(candidate+'_matched_only');out.mkdir(exist_ok=True);assert not (out/'inference_complete.json').exists()
 for name in names:shutil.copyfile(R/'runs'/(candidate if name in eligible else base)/name,out/name)
 (out/'inference_complete.json').write_text(json.dumps({'complete':True,'provided_clean_used_in_inference':False,'input_files':names,'parents':[base,candidate],'eligibility_source':'r9consensus_trainbank_input','eligibility_rule':'Noisy-only cross-speaker coherent-noise matcher and effective-reference confidence; never reference scores or noise labels','eligible_files':sorted(eligible),'unmatched_fallback':'Exact original baseline waveform','fixed_global_recipe':True,'reference_gain_or_time_fitted':False},indent=2));print(out.name,flush=True)
