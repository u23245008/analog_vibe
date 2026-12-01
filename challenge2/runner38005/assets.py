"""Offline-only asset verification; inference never downloads models."""
import hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def verify_assets():
 manifest=json.loads((ROOT/'assets38005/manifest.json').read_text(encoding='utf-8'))
 for row in manifest['files']:
  p=ROOT/row['path']
  if not p.is_file() or p.stat().st_size!=row['bytes']:
   raise RuntimeError('Missing/incomplete asset: '+row['path']+'; run git lfs pull before inference')
  with p.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
  if actual!=row['sha256']:raise RuntimeError('Asset checksum mismatch: '+row['path'])
 return manifest
