# SPDX-License-Identifier: Apache-2.0
# Upstream tests: Copyright contributors to the vLLM project (PR71919).
"""Run pinned upstream tests without installing pytest; optional CUDA replay probe."""
import argparse
import contextlib
import importlib
import json
from pathlib import Path
import random
import signal
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

parser=argparse.ArgumentParser()
parser.add_argument('--flavor',choices=['original','candidate'],required=True)
parser.add_argument('--cuda',action='store_true')
parser.add_argument('--out',type=Path,required=True)
parser.add_argument('--guard-ready',type=Path)
parser.add_argument('--latched-stop',type=Path)
args=parser.parse_args()
def guard():
 if not args.cuda:return
 assert args.guard_ready and args.latched_stop,'CUDA probes require a real external owner-scoped runtime guard and stop-latch path'
 ready=json.loads(args.guard_ready.read_text())
 assert ready['healthy'] and 0<=time.time()-ready['at']<15,'External guard is stale or unhealthy'
 assert not args.latched_stop.exists(),'External safety stop is latched'
guard()
signal.signal(signal.SIGALRM,lambda *_:(_ for _ in ()).throw(TimeoutError('Regression deadline')))
signal.alarm(120)
BASE=Path(__file__).resolve().parent
import torch
import vllm.models.qwen4_exp.nvidia as package
package.__path__.insert(0,str(BASE/args.flavor/'vllm/models/qwen4_exp/nvidia'))
# The upstream test module imports model before qsa, whose back-reference is circular.
importlib.import_module(package.__name__+'.model')

class MonkeyPatch:
 def __init__(self):self.stack=contextlib.ExitStack()
 def setattr(self,obj,name,value):self.stack.enter_context(patch.object(obj,name,value))
 def undo(self):self.stack.close()

source=(BASE/'upstream_tests.py').read_text()
if not args.cuda:
 source=source.replace('torch.device("cuda" if torch.cuda.is_available() else "cpu")','torch.device("cpu")')
namespace={'torch':torch,'pytest':SimpleNamespace(MonkeyPatch=MonkeyPatch),'SimpleNamespace':SimpleNamespace}
exec(compile(source,'upstream_tests.py','exec'),namespace)
rows=[]
def check(name,fn):
 began=time.monotonic()
 try:
  fn();row={'test':name,'passed':True}
 except AssertionError as e:row={'test':name,'passed':False,'failure':str(e) or 'AssertionError'}
 row['elapsed_s']=time.monotonic()-began;rows.append(row)

for name in ['test_qsa_mtp_index_share_masks_padded_positions_on_skip_topk','test_qsa_mtp_process_weights_materializes_inert_topk_buffers']:
 guard()
 m=MonkeyPatch()
 try:check(name,lambda name=name:namespace[name](m) if 'monkeypatch' in namespace[name].__code__.co_varnames else namespace[name]())
 finally:m.undo()

def cuda_replay():
 from vllm.models.qwen4_exp.nvidia import qsa as qsa_mod
 device='cuda';captured={}
 class Indexer:
  skip_topk=True;block_topk=4;raw_key_cache=SimpleNamespace(prefix='probe.indexer.raw')
  def __call__(self,projected_qk,positions,out,**kwargs):return out,(torch.zeros((4,4,16),dtype=torch.bfloat16,device=device),torch.ones((4,4,16),dtype=torch.bfloat16,device=device))
 def capture(*a,**kw):captured['positions']=kw['positions'].clone()
 logical=torch.tensor([31,45,12,-1],dtype=torch.int64,device=device)
 positions=torch.tensor([31,45,12,16050],dtype=torch.int64,device=device)
 indices=torch.tensor([[0,1,2,-1],[0,1,2,3],[0,1,-1,-1],[4000,4001,4002,4003]],dtype=torch.int32,device=device)
 main=SimpleNamespace(num_actual_tokens=4,slot_mapping=torch.tensor([0,1,2,-1],dtype=torch.int64,device=device),max_query_len=1)
 idx=SimpleNamespace(token_to_req=torch.tensor([0,1,2,0],dtype=torch.int32,device=device),logical_positions=logical)
 owner=SimpleNamespace(layer_name='probe.attn',kv_cache=torch.zeros((2,1,16,32),dtype=torch.bfloat16,device=device),index_group=None,topk_indices_buffer=indices,topk_positions_buffer=positions,_max_decode_query_len=4,indexer=Indexer(),impl=SimpleNamespace(forward=capture))
 out=torch.empty((4,4,16),dtype=torch.bfloat16,device=device);dummy=torch.zeros((4,1),dtype=torch.bfloat16,device=device);arange=torch.arange(4,device=device)
 def run():qsa_mod.Qwen4ExpQSAAttention._run_qsa(owner,dummy,arange,None,None,None,out,None,dummy)
 with patch.object(qsa_mod,'get_forward_context',lambda:SimpleNamespace(attn_metadata={'probe.attn':main,'probe.indexer.raw':idx})):
  side=torch.cuda.Stream();side.wait_stream(torch.cuda.current_stream())
  with torch.cuda.stream(side):
   for _ in range(3):run()
  torch.cuda.current_stream().wait_stream(side)
  graph=torch.cuda.CUDAGraph()
  with torch.cuda.graph(graph):run()
  rng=random.Random(71919);mismatches=[];probes=[]
  for live in [3,4,3,1,3,4,3]*4:
   old=[rng.randrange(1,100000) for _ in range(4)];lp=[rng.randrange(1,1000) if i<live else -1 for i in range(4)];expected=[old[i] if i<live else -1 for i in range(4)]
   logical.copy_(torch.tensor(lp,dtype=torch.int64,device=device));positions.copy_(torch.tensor(old,dtype=torch.int64,device=device));graph.replay();torch.cuda.synchronize()
   actual=captured['positions'].tolist();probe={'live':live,'logical':lp,'prior_positions':old,'actual':actual,'expected':expected};probes.append(probe)
   if actual!=expected:mismatches.append(probe)
 rows.append({'test':'cuda_graph_replay_evidence','passed':not mismatches,'replays':len(probes),'mismatch_count':len(mismatches),'probes':probes})
 assert not mismatches,str(mismatches[:2])

if args.cuda:
 guard();check('cuda_graph_3_4_3_inert_padding',cuda_replay);guard()
report={'flavor':args.flavor,'device_mode':'cuda' if args.cuda else 'cpu_adaptation','upstream_pr':71919,'upstream_head':'763c10a9b3ff2ba8ce1f3947382aa6e6005ec77b','rows':rows,'all_passed':all(r['passed'] for r in rows),'note':'CPU mode changes only the materialization target to CPU; CUDA mode runs the original test device selection plus a captured _run_qsa boundary probe; attention itself is stubbed, model E2E is separate'}
args.out.write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='rows'}),flush=True)
for row in rows:print(json.dumps({k:v for k,v in row.items() if k!='probes'}),flush=True)
if args.flavor=='candidate':assert report['all_passed'],'Patched regression failed'
