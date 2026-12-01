"""Aggregate already-completed numerical scores by non-Clean metadata; no waveform IO."""
import sys
from pathlib import Path
import json,csv,argparse,statistics
R=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('candidates',nargs='+');a=p.parse_args()
data=Path(json.loads((R/'DATA_POLICY.json').read_text())['dataset_root']);allowed=['noisy_path','noise_category','noise_collection','noise_code'];rows=[{k:v for k,v in row.items() if k in allowed} for row in csv.DictReader((data/'validation/samples.csv').open(encoding='utf-8-sig'))];meta={Path(row['noisy_path']).name:row for row in rows};base={r['file']:r for r in json.loads((R/'runs/r9_consensus_decoupled_a25_p100/per_file_scores.json').read_text())}
def summary(values):
 return {'files':len(values),'mean_pesq_wb':statistics.mean(r['pesq_wb'] for r in values),'mean_snr_db':statistics.mean(r['snr_db'] for r in values),'mean_pesq_delta':statistics.mean(r['pesq_wb']-base[r['file']]['pesq_wb'] for r in values),'min_pesq_wb':min(r['pesq_wb'] for r in values),'declined_over_0_05':sum(r['pesq_wb']<base[r['file']]['pesq_wb']-.05 for r in values)}
for name in a.candidates:
 assert Path(name).name==name
 folder=R/'runs'/name;e=json.loads((folder/'evaluation.json').read_text());assert e['files']==164 and e['all_io_checks_passed'];scores=json.loads((folder/'per_file_scores.json').read_text());assert {r['file'] for r in scores}==set(meta)
 groups={cat:summary([r for r in scores if meta[r['file']]['noise_category']==cat]) for cat in sorted({r['noise_category'] for r in rows})}
 held=[r for r in scores if meta[r['file']]['noise_category'] in ['alarm_siren','animal','wind']]
 j={'candidate':name,'provided_clean_audio_read':False,'metadata_use':'Post-output score analysis only, never inference routing','overall':summary(scores),'category_holdout_for_r11_only':summary(held),'by_noise_category':groups,'limitation':'Categories excluded only from R11 weight updates; the full retrieval bank and public pretraining may contain them, so this is not end-to-end unseen-category proof'}
 (folder/'noise_category_diagnostics.json').write_text(json.dumps(j,indent=2));print(json.dumps({k:v for k,v in j.items() if k!='by_noise_category'}),flush=True)
