"""Download pinned external models used only by archived experiments."""
from pathlib import Path
import argparse,hashlib,json,urllib.request,shutil
ROOT=Path(__file__).resolve().parents[1]

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def main():
    manifest=json.loads((ROOT/'research/optional_models.json').read_text())
    p=argparse.ArgumentParser();p.add_argument('--models',nargs='+',choices=sorted(manifest),required=True);a=p.parse_args()
    for name in a.models:
        for item in manifest[name]:
            dest=(ROOT/item['destination']).resolve();assert dest.is_relative_to(ROOT)
            if dest.exists():
                if sha(dest)!=item['sha256']:raise RuntimeError(f'Existing file differs from pinned source: {dest}')
                print(f'Already verified: {item["destination"]}');continue
            dest.parent.mkdir(parents=True,exist_ok=True)
            if 'repo' in item:
                from huggingface_hub import hf_hub_download
                path=Path(hf_hub_download(repo_id=item['repo'],revision=item['revision'],filename=item['filename'],local_dir=dest.parent))
                if path.resolve()!=dest:shutil.copyfile(path,dest)
            else:
                temporary=dest.with_suffix(dest.suffix+'.part')
                urllib.request.urlretrieve(item['url'],temporary)
                if sha(temporary)!=item['sha256']:raise RuntimeError(f'Download checksum mismatch: {temporary}')
                temporary.replace(dest)
            if sha(dest)!=item['sha256']:raise RuntimeError(f'Download checksum mismatch: {dest}')
            print(f'Downloaded and verified: {item["destination"]}',flush=True)

if __name__=='__main__':main()
