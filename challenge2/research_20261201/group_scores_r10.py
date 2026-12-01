"""Summarize already completed numerical evaluations; never reads Clean audio.
Group labels are frozen Noisy-derived diagnostics, not used for inference.
"""
import sys
from pathlib import Path
import json,argparse,statistics,math
R=Path(__file__).resolve().parent

def main():
 p=argparse.ArgumentParser();p.add_argument('candidates',nargs='+');a=p.parse_args();groups=json.loads((R/'noisy_adaptation_r10/validation_noise_groups.json').read_text());assert groups['complete'] and not groups['provided_clean_used'] and not groups['used_for_training_or_checkpoint_selection'];ids={r['file']:r['withheld_texture_group'] for r in groups['rows']};base='r9_consensus_decoupled_a25_p100';public='r9_gap_exact';control={n:{r['file']:r for r in json.loads((R/'runs'/n/'per_file_scores.json').read_text())} for n in [base,public]}
 for name in a.candidates:
  d=R/'runs'/name;meta=json.loads((d/'inference_complete.json').read_text());ev=json.loads((d/'evaluation.json').read_text());rows=json.loads((d/'per_file_scores.json').read_text());assert meta['complete'] and not meta['provided_clean_used_in_inference'] and ev['files']==len(rows)==164 and ev['excluded_files']==0
  summary={}
  for group in ['all','withheld_texture','other_texture']:
   selected=[r for r in rows if group=='all' or ids[r['file']]==(group=='withheld_texture')];pesq=sorted(r['pesq_wb'] for r in selected);snr=[r['snr_db'] for r in selected];k=max(1,math.ceil(len(pesq)*.1));s={'files':len(pesq),'mean_pesq_wb':statistics.mean(pesq),'mean_snr_db':statistics.mean(snr),'min_pesq_wb':min(pesq),'lowest_10pct_mean_pesq':statistics.mean(pesq[:k]),'below_3_pesq':sum(v<3 for v in pesq)}
   for tag in [base,public]:
    s['vs_'+tag]={'mean_pesq_delta':statistics.mean(r['pesq_wb']-control[tag][r['file']]['pesq_wb'] for r in selected),'mean_snr_delta':statistics.mean(r['snr_db']-control[tag][r['file']]['snr_db'] for r in selected),'improved_at_least_005_pesq':sum(r['pesq_wb']-control[tag][r['file']]['pesq_wb']>=.05 for r in selected),'declined_at_least_005_pesq':sum(r['pesq_wb']-control[tag][r['file']]['pesq_wb']<=-.05 for r in selected)}
   summary[group]=s
  j={'candidate':name,'provided_clean_waveforms_read_by_this_script':False,'inputs':'Completed numerical scores and Noisy-derived group labels only','group_limitation':groups['limitations'],'summary':summary};(d/'group_diagnostics.json').write_text(json.dumps(j,indent=2));print(json.dumps({'candidate':name,'all':summary['all'],'withheld_texture':summary['withheld_texture']}),flush=True)
if __name__=='__main__':main()
