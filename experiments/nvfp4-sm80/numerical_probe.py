# SPDX-License-Identifier: Apache-2.0
"""Bounded sm80 prototype checks. Run only inside the owned idle server container."""
import argparse,hashlib,importlib.util,json,math,signal,statistics,sys,time,traceback
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--kernel',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--guard-ready',type=Path,required=True);p.add_argument('--latched-stop',type=Path,required=True);a=p.parse_args()
def guard():
 assert not a.latched_stop.exists(),'Safety stop is latched'
 r=json.loads(a.guard_ready.read_text());assert r['healthy'] and 0<=time.time()-r['at']<15,'External guard unavailable'
guard()
signal.signal(signal.SIGALRM,lambda s,f:(_ for _ in ()).throw(TimeoutError('NVFP4 micro deadline')));signal.alarm(720)
report={'source_sha256':{a.kernel.name:hashlib.sha256(a.kernel.read_bytes()).hexdigest()},'complete':False,'tests':[],'started_at':time.time(),'note':'Prototype only, no model-serving claims'}
def store():a.out.write_text(json.dumps(report,indent=2))
try:
 import torch
 # Keep the same package-relative imports as the installed ops module.
 from vllm.models.qwen4_exp.nvidia.ops import qsa as stock
 name='vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4_sm80'
 spec=importlib.util.spec_from_file_location(name,a.kernel);mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod;spec.loader.exec_module(mod)
 assert torch.cuda.get_device_capability()==(8,0)
 torch.manual_seed(71919);torch.backends.cuda.matmul.allow_tf32=False
 def err(x,y):
  d=(x.float()-y.float());return {'relative_rms':float(d.square().mean().sqrt()/y.float().square().mean().sqrt().clamp_min(1e-12)),'max_abs':float(d.abs().max())}
 def encode_cpu(x):
  shape=x.shape;g=x.cpu().float().reshape(-1,16);ab=g.abs();am=ab.max(-1).values
  scale=(am*(1.0/6.0)).clamp(2**-9,448).to(torch.float8_e4m3fn)
  ss=scale.float()[:,None]
  codes=sum((ab>ss*t if gt else ab>=ss*t).int() for t,gt in [(.25,True),(.75,False),(1.25,True),(1.75,False),(2.5,True),(3.5,False),(5,True)])
  signs=(g.view(torch.int32)>>31)&1;codes=(codes|(signs<<3)).reshape(*shape[:-1],128,2)
  packed=(codes[...,0]|codes[...,1]<<4).byte();scales=scale.view(torch.uint8).reshape(*shape[:-1],16)
  return torch.cat([packed,scales],-1)
 def decode_cpu(x):
  raw=x.cpu();codes=torch.stack([raw[...,:128]&15,raw[...,:128]>>4],-1).reshape(*raw.shape[:-1],256).long()
  lut=torch.tensor([0,.5,1,1.5,2,3,4,6,0,-.5,-1,-1.5,-2,-3,-4,-6])
  scales=raw[...,128:].contiguous().view(torch.float8_e4m3fn).float().repeat_interleave(16,-1)
  return (lut[codes]*scales).to(torch.bfloat16)
 # Edge/tie fixtures, exact packed-byte comparison with the native-format CPU reference.
 vals=torch.randn((96,2,256),dtype=torch.bfloat16)
 vals[0]=0;vals[1]=torch.tensor(-0.,dtype=torch.bfloat16)
 for i,scale in enumerate([2**-12,2**-9,2**-6,.125,1.,16.,128.,448.]):
  row=torch.tensor([0,-0.,.25,.75,1.25,1.75,2.5,3.5,5.,6.,-.25,-.75,-1.25,-1.75,-2.5,-6.])*scale
  vals[2+i]=row.repeat(16).reshape(1,256).repeat(2,1).to(torch.bfloat16)
 vals[-1]*=10000
 reference=encode_cpu(vals);cache=torch.full((8,16,2,144),0xAA,dtype=torch.uint8,device='cuda')
 slots=torch.arange(96,dtype=torch.int64,device='cuda');mod.store_cache(cache,slots,vals.cuda());torch.cuda.synchronize()
 assert torch.equal(cache.cpu().reshape(-1,2,144)[:96],reference),'Encoder packed bytes differ from CPU reference'
 before=cache.clone();invalid=torch.tensor([-1,128,999999],dtype=torch.int64,device='cuda');mod.store_cache(cache,invalid,vals[:3].cuda());torch.cuda.synchronize();assert torch.equal(cache,before),'Invalid slot modified cache'
 report['tests'].append({'test':'encoder_byte_exact_edge_ties_and_invalid_slots','passed':True,'rows':96,'bytes_compared':reference.numel()});store()
 for page in [16,512]:
  guard()
  length=2048;blocks=length//page
  keys=torch.randn((length,2,256),dtype=torch.bfloat16);values=torch.randn_like(keys)*.5
  ck=torch.zeros((blocks,page,2,144),dtype=torch.uint8,device='cuda');cv=torch.zeros_like(ck);slots=torch.arange(length,dtype=torch.int64,device='cuda')
  mod.store_cache(ck,slots,keys.cuda());mod.store_cache(cv,slots,values.cuda());torch.cuda.synchronize()
  assert torch.equal(ck.cpu().reshape(length,2,144),encode_cpu(keys))
  dk=decode_cpu(ck).cuda();dv=decode_cpu(cv).cuda()
  bk=keys.reshape(blocks,page,2,256).cuda();bv=values.reshape(blocks,page,2,256).cuda()
  table=torch.arange(blocks,dtype=torch.int32,device='cuda').repeat(4,1)
  for n in [1,4,12,16,64,256,1024]:
   q=torch.randn((n,16,256),dtype=torch.bfloat16,device='cuda');gate=torch.randn_like(q)
   poslist=([0,3,4,31,1023,1022,2047,-1]*math.ceil(n/8))[:n]
   positions=torch.tensor(poslist,dtype=torch.int64,device='cuda');requests=torch.tensor([i%4 if pos>=0 else -1 for i,pos in enumerate(poslist)],dtype=torch.int32,device='cuda')
   indices=torch.full((n,512),-1,dtype=torch.int32,device='cuda')
   for i,pos in enumerate(poslist):
    visible=max(pos+1,0)//4
    if visible:indices[i,:visible]=torch.randperm(visible,device='cuda').int()
   for prefill in [False,True]:
    guard()
    out=torch.empty_like(q);baseline=torch.empty_like(q);unquantized=torch.empty_like(q)
    def run():return mod.sparse_attention(q,ck,cv,indices,table,requests,prefill,out,gate,256**-.5,1.0,positions=positions,compress_ratio=4,valid_counts=None)
    run();stock.qsa_sparse_paged_attention(q,dk,dv,indices,table,requests,prefill,baseline,output_gate=gate,positions=positions,compress_ratio=4)
    stock.qsa_sparse_paged_attention(q,bk,bv,indices,table,requests,prefill,unquantized,output_gate=gate,positions=positions,compress_ratio=4)
    torch.cuda.synchronize();e=err(out,baseline);quant=err(out,unquantized)
    assert torch.isfinite(out).all() and e['relative_rms']<.012,e
    if -1 in poslist:assert out[poslist.index(-1)].count_nonzero()==0,'Padded row not inert'
    # Independent FP32 reference for a row with a causal open tail.
    r=poslist.index(1022) if 1022 in poslist else max(range(n),key=lambda i:poslist[i]);pos=poslist[r];visible=(pos+1)//4;sel=indices[r,:visible].cpu().long();ts=(sel[:,None]*4+torch.arange(4)).flatten().tolist()+list(range(visible*4,pos+1))
    kk=dk.reshape(length,2,256)[ts].repeat_interleave(8,dim=1).float();vv=dv.reshape(length,2,256)[ts].repeat_interleave(8,dim=1).float()
    scores=torch.einsum('hd,thd->ht',q[r].float(),kk)*256**-.5
    ref=torch.einsum('ht,thd->hd',scores.softmax(-1),vv).to(torch.bfloat16).float()*torch.sigmoid(gate[r].float());ref=ref.to(torch.bfloat16)
    independent=err(out[r],ref);assert independent['relative_rms']<.02,independent
    # CUDA graph replay verifies fixed-buffer use and dynamic inert positions.
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
     for _ in range(3):run()
    torch.cuda.current_stream().wait_stream(stream);graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):run()
    for _ in range(4):graph.replay()
    torch.cuda.synchronize();assert err(out,baseline)['relative_rms']<.012
    samples=[]
    for _ in range(3):
     start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
     for _ in range(25):graph.replay()
     end.record();end.synchronize();samples.append(start.elapsed_time(end)*1000/25)
    baseline_graph=torch.cuda.CUDAGraph()
    def baseline_call():return stock.qsa_sparse_paged_attention(q,bk,bv,indices,table,requests,prefill,unquantized,output_gate=gate,positions=positions,compress_ratio=4)
    with torch.cuda.stream(stream):
     for _ in range(3):baseline_call()
    torch.cuda.current_stream().wait_stream(stream)
    with torch.cuda.graph(baseline_graph):baseline_call()
    bsamples=[]
    for _ in range(3):
     start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record()
     for _ in range(25):baseline_graph.replay()
     end.record();end.synchronize();bsamples.append(start.elapsed_time(end)*1000/25)
    report['tests'].append({'test':'sparse_attention','passed':True,'page_size':page,'rows':n,'prefill':prefill,'vs_dequantized_bf16_reference':e,'vs_original_bf16_cache':quant,'independent_fp32_reference':independent,'nvfp4_graph_median_us':statistics.median(samples),'bf16_graph_median_us':statistics.median(bsamples),'micro_speed_ratio':statistics.median(bsamples)/statistics.median(samples),'performance_note':'Small cache fits L2; not end-to-end tok/s'});store()
 report.update(complete=True,ended_at=time.time(),all_passed=True);store()
 print(json.dumps({'complete':True,'tests':len(report['tests'])}),flush=True)
except BaseException as exc:
 report.update(error=str(exc),traceback=traceback.format_exc(),ended_at=time.time());store();raise
finally:signal.alarm(0)
