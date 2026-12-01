"""Remove explicitly audited legacy CNN artifacts from three branch tips, no history rewrite."""
import sys
from pathlib import Path
import subprocess,json,argparse
V=Path(__file__).resolve().parent.parent
PLANS=[('challenge2/baseline-3.6900-research-20261129','analog_vibe','4c0f764c4064c3678f99fa3101d873ad90d1584b'),('main','analog_vibe_cleanup_main_20261130','f3543608e002255a9b6a33e225ff051ab2206076'),('challenge2/preferred-3.3556-20261127','analog_vibe_cleanup_previous_20261130','0d9e49bc91ef6f5f8b217579667284ec56a4c49a')]
BASE_FILES=['data.py','evaluate.py','experiment.py','metrics.py','model.py','README_CNN_history.md','checkpoints/mask_cnn.pt','runs/001_baseline']
NOTE='과거 Train Clean 지도학습 CNN의 코드·가중치·실험 결과는 2026-11-30 현재 브랜치에서 제거했습니다. 현재 Noisy-only 실행기와 연구 자료는 유지합니다. 이 삭제는 과거 Git 커밋을 변경하지 않습니다.'
def git(root,*args):return subprocess.check_output(['git','-C',str(root),*args],text=True,encoding='utf-8').strip()
def main():
 p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');a=p.parse_args();report=[]
 for branch,folder,head in PLANS:
  root=(V/folder).resolve();assert root.is_relative_to(V.resolve()) and root!=V.resolve();assert git(root,'rev-parse','HEAD')==head;assert not git(root,'status','--porcelain');tracked=set(git(root,'ls-files').splitlines());targets=list(BASE_FILES)
  if branch=='main':targets+=['main_cnn_history.py'];assert (root/'main.py').exists() and 'denoise_369.py' in (root/'main.py').read_text(encoding='utf-8-sig')
  else:
   assert 'saved CNN' in (root/'main.py').read_text(encoding='utf-8-sig');targets+=['main.py']
  for name in targets:
   absolute=(root/name).resolve();assert absolute.is_relative_to(root) and absolute!=root;assert absolute.exists();assert name in tracked or any(n.startswith(name+'/') for n in tracked)
  removed=sorted(n for n in tracked if n in targets or any(n.startswith(t+'/') for t in targets));documents=[n for n in ['README.md','README_3.3556_history.md','challenge2/README.md'] if (root/n).exists()];row={'branch':branch,'worktree':str(root),'before':head,'removed_files':removed,'updated_documents':documents};report.append(row)
  if not a.apply:continue
  subprocess.run(['git','-C',str(root),'--literal-pathspecs','rm','-r','--',*targets],check=True,capture_output=True)
  for name in documents:
   path=root/name;text=path.read_text(encoding='utf-8-sig');lines=[]
   for line in text.splitlines():
    if '[기존 CNN 실험 설명]' in line:continue
    if '기존 루트 CNN 코드와 기록은 보존했습니다.' in line:line=NOTE
    line=line.replace(' 기존 루트 CNN 자료는 별도 역사 자료이며 이번 연구에서 분석·참조하지 않았습니다.','')
    line=line.replace(' 기존 CNN 진입점은 `main_cnn_history.py`에 보존했습니다.','')
    line=line.replace('현재 버전은 루트의 `main.py` 대신 **`challenge2/denoise.py`**를 실행합니다.','3.3556 버전은 **`challenge2/denoise.py`**를 실행합니다.')
    if name=='challenge2/README.md' and '저장소 루트의 `main.py`, `model.py`, `checkpoints/`' in line:
     line='이 문서의 `denoise.py`는 3.3556 실행기입니다. 최신 버전의 실행 방법은 [저장소 루트 README](../README.md)를 확인하세요. '+NOTE
    lines.append(line)
   text='\n'.join(lines)+'\n';assert 'README_CNN_history.md' not in text and 'main_cnn_history.py' not in text and 'runs/001_baseline' not in text and 'checkpoints/mask_cnn.pt' not in text;path.write_text(text,encoding='utf-8')
  ignore=root/'.gitignore';content=ignore.read_text(encoding='utf-8-sig');content+='\n# Retired Clean-supervised CNN artifacts\n/checkpoints/mask_cnn.pt\n/runs/001_baseline/\n';ignore.write_text(content,encoding='utf-8')
  subprocess.run(['git','-C',str(root),'add','--',*documents,'.gitignore'],check=True);diff=git(root,'diff','--cached','--name-only').splitlines();assert set(diff)==set(removed+documents+['.gitignore']);assert not git(root,'diff','--name-only');subprocess.run(['git','-C',str(root),'diff','--cached','--check'],check=True)
 (Path(__file__).resolve().parent/('legacy_cnn_removal_applied_20261130.json' if a.apply else 'legacy_cnn_removal_plan_20261130.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps([{'branch':x['branch'],'deleted':len(x['removed_files']),'documents':x['updated_documents']} for x in report],ensure_ascii=False))
if __name__=='__main__':main()
