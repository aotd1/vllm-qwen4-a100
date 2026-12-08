# SPDX-License-Identifier: Apache-2.0
"""Verify and apply this experiment to an isolated build tree; never imports CUDA."""
import argparse,hashlib,json,shutil,subprocess,tempfile
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True,help='Existing site-packages or copied source root in an isolated build');a=p.parse_args()
base=Path(__file__).resolve().parent;manifest=json.loads((base/'manifest.json').read_text());files=manifest['files']
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
assert a.root.is_dir()
if all((a.root/n).is_file() and digest(a.root/n)==v['candidate_sha256'] for n,v in files.items()):
 print('All candidate source hashes already match');raise SystemExit(0)
for n,v in files.items():
 path=a.root/n
 if v.get('new_file'):assert not path.exists(),'New module already exists with an unexpected hash'
 else:assert path.is_file() and digest(path)==v['preimage_sha256'],'Unexpected pinned preimage: '+n
with tempfile.TemporaryDirectory(prefix='qwen4-nvfp4-port-') as temporary:
 stage=Path(temporary)
 for n,v in files.items():
  dst=stage/n;dst.parent.mkdir(parents=True,exist_ok=True)
  if v.get('new_file'):shutil.copyfile(base/'qsa_nvfp4_sm80.py',dst)
  else:shutil.copy2(a.root/n,dst)
 subprocess.run(['patch','--batch','--fuzz=0','-p1','-d',str(stage),'-i',str(base/'port.patch')],check=True)
 for n,v in files.items():
  assert digest(stage/n)==v['candidate_sha256'],'Patched source hash mismatch: '+n
  compile((stage/n).read_text(),n,'exec')
 for n in files:
  dst=a.root/n;dst.parent.mkdir(parents=True,exist_ok=True)
  tmp=dst.with_name(dst.name+'.qwen4-port-tmp');shutil.copy2(stage/n,tmp);tmp.replace(dst)
print('Four candidate source hashes verified; no model or CUDA code imported')
