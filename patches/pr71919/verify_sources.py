# SPDX-License-Identifier: Apache-2.0
"""Verify the pinned preimage or patched Python files without importing CUDA libraries."""
import argparse
import hashlib
import json
from pathlib import Path
import importlib.util

p=argparse.ArgumentParser()
p.add_argument('--phase',choices=['original','candidate'],required=True)
a=p.parse_args()
manifest=json.loads((Path(__file__).parent/'manifest.json').read_text())
assert set(manifest['files'])=={'model.py','mtp.py','qsa.py'}
spec=importlib.util.find_spec('vllm');assert spec and spec.origin
root=Path(spec.origin).parent/'models/qwen4_exp/nvidia'
for name,hashes in manifest['files'].items():
 source=(root/name).read_bytes();actual=hashlib.sha256(source).hexdigest()
 assert actual==hashes[a.phase+'_sha256'],f'Pinned source mismatch: {name}'
 compile(source,str(root/name),'exec')
print(json.dumps({'phase':a.phase,'verified_files':len(manifest['files'])}))
