#!/usr/bin/python3
"""HTTP-only cold/warm concurrency matrix. Requires an external healthy runtime guard. Never restarts/stops the server."""
import argparse
import os
import concurrent.futures as cf
import hashlib
import json
import math
import secrets
import signal
import statistics as st
import subprocess as sp
import threading
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT=Path('results/local-run')
URL='http://127.0.0.1:8080'
UUID=None
MODEL='qwen4'
GUARD_READY=None
LATCH=None
TELEMETRY=None
CONCURRENCY=[1,2,3,4]
MTP_TOKENS=3
CONTEXT_LIMIT=262144
N=261888;OUT=256;REPEATS=2
ROWS=ROOT/'results.jsonl'
DEADLINE=time.monotonic()+43*60

def status(**v):
    p=ROOT/'status.json';t=p.with_suffix('.tmp');t.write_text(json.dumps({'at':time.time(),**v},indent=2));t.replace(p)
def stopped(sig,frame):raise RuntimeError('Client stopped by signal '+str(sig))
for sig in [signal.SIGTERM,signal.SIGINT]:signal.signal(sig,stopped)
def api(path,body=None,timeout=600):
    r=urllib.request.Request(URL+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json',**({'Authorization':'Bearer '+os.environ['VLLM_API_KEY']} if os.environ.get('VLLM_API_KEY') else {})})
    return urllib.request.urlopen(r,timeout=timeout)
def guard():
    assert time.monotonic()<DEADLINE,'Benchmark client deadline'
    assert GUARD_READY is not None, 'Configure an owner-scoped external runtime guard'
    r=json.loads(GUARD_READY.read_text())
    assert r['healthy'] and 0<=time.time()-r['at']<15,'Production guard unavailable'
    assert LATCH is None or not LATCH.exists(),'Production safety stop latched'
def metrics():
    with api('/metrics',timeout=10) as f:lines=f.read().decode().splitlines()
    values={}
    names=['num_requests_running','num_requests_waiting','num_preemptions_total','kv_cache_usage_perc','request_success_total','prefix_cache_hits_total','prefix_cache_queries_total','spec_decode_num_drafts_total','spec_decode_num_draft_tokens_total','spec_decode_num_accepted_tokens_total']
    for name in names:
        vs=[]
        for l in lines:
            if l.startswith('vllm:'+name+'{') or l.startswith('vllm:'+name+' '):vs.append(float(l.split()[-1]))
        if vs:values[name]=sum(vs)
    return values
def cool_idle():
    began=time.monotonic();idle_since=None
    while True:
        guard();m=metrics()
        if m.get('num_requests_running',0)==m.get('num_requests_waiting',0)==0:
            if idle_since is None:idle_since=time.monotonic()
        else:idle_since=None
        x=ET.fromstring(sp.check_output(['nvidia-smi','-i',UUID,'-q','-x'],text=True,timeout=10)).find('gpu')
        core=float(x.findtext('temperature/gpu_temp').split()[0]);hbm=float(x.findtext('temperature/memory_temp').split()[0])
        if idle_since and time.monotonic()-idle_since>=6 and core<=55 and hbm<=65:
            return {'cooldown_idle_s':time.monotonic()-began,'temperature_before':{'core':core,'hbm':hbm}}
        assert time.monotonic()-began<600,'Could not obtain idle, cooled production slot'
        time.sleep(2)
def request(prompt,salt,barrier):
    payload={'model':MODEL,'prompt':prompt,'max_tokens':OUT,'temperature':0,'ignore_eos':True,'seed':42,'stream':True,'stream_options':{'include_usage':True,'continuous_usage_stats':True},'cache_salt':salt}
    barrier.wait();start=time.monotonic();first=last=None;first_tokens=None;usage=None;events=[];texts=[]
    with api('/v1/completions',payload) as f:
        for line in f:
            if not line.startswith(b'data: '):continue
            data=line[6:].strip()
            if data==b'[DONE]':break
            c=json.loads(data)
            if c.get('error'):raise RuntimeError(c['error'])
            if c.get('usage'):usage=c['usage']
            for choice in c.get('choices',[]):
                if choice.get('text'):
                    now=time.monotonic();first=now if first is None else first;last=now
                    count=usage['completion_tokens'] if usage else None
                    assert count is not None,'Continuous token usage missing'
                    if first_tokens is None:first_tokens=count
                    events.append({'at':now,'tokens':count});texts.append(choice['text'])
    end=time.monotonic()
    assert usage and usage['prompt_tokens']==N and usage['completion_tokens']==OUT,usage
    assert first and last>first
    return {'start':start,'first':first,'last':last,'end':end,'first_chunk_tokens':first_tokens,'ttft_s':first-start,'e2e_s':end-start,'decode_tokens_s':(OUT-first_tokens)/(last-first),'usage':usage,'output_sha256':hashlib.sha256(''.join(texts).encode()).hexdigest(),'chunk_events':events}
def batch(c,rep,attempt,phase,prompts,salts):
    status(state='running',concurrency=c,repeat=rep,attempt=attempt,phase=phase+'-cooling')
    thermal=cool_idle();before=metrics();samples=[];done=threading.Event();barrier=threading.Barrier(c)
    status(state='running',concurrency=c,repeat=rep,attempt=attempt,phase=phase)
    epoch_start=time.time()
    def observe():
        while not done.is_set():
            try:samples.append({'at':time.time(),**metrics()})
            except Exception as exc:samples.append({'error':str(exc)})
            done.wait(.1)
    t=threading.Thread(target=observe,daemon=True);t.start()
    try:
        with cf.ThreadPoolExecutor(max_workers=c) as pool:
            fs=[pool.submit(request,p,s,barrier) for p,s in zip(prompts,salts)];rs=[f.result() for f in fs]
    finally:done.set();t.join(timeout=5)
    epoch_end=time.time();time.sleep(5.5);guard();after=metrics()
    overlap_start=max(r['first'] for r in rs);overlap_end=min(r['last'] for r in rs);overlap=overlap_end-overlap_start
    def count_at(r,t):return max([0]+[e['tokens'] for e in r['chunk_events'] if e['at']<=t])
    common_tokens=sum(count_at(r,overlap_end)-count_at(r,overlap_start) for r in rs) if overlap>0 else 0
    cached=[r['usage'].get('prompt_tokens_details',{}).get('cached_tokens',0) for r in rs]
    preempt=after.get('num_preemptions_total',0)-before.get('num_preemptions_total',0)
    finished=after.get('request_success_total',0)-before.get('request_success_total',0)
    running=max((s.get('num_requests_running',0) for s in samples),default=0)
    failures=[]
    if running!=c:failures.append('observed concurrency '+str(running))
    if overlap<=0:failures.append('no common decode interval')
    if preempt:failures.append('preemptions')
    if finished!=c:failures.append('foreign/completion counter mismatch '+str(finished))
    if after.get('num_requests_running',0) or after.get('num_requests_waiting',0):failures.append('other production requests after case')
    if phase=='cold' and any(cached):failures.append('cold cache hit')
    if phase=='warm' and min(cached)<.90*N:failures.append('warm cached fraction below 90% validation floor')
    row={'concurrency':c,'repeat':rep,'attempt':attempt,'phase':phase,'started_at':epoch_start,'ended_at':epoch_end,'input_tokens_per_request':N,'output_tokens_per_request':OUT,'requests':rs,'cached_tokens':cached,'cached_fraction':sum(cached)/(c*N),'max_running':running,'simultaneous_decode_s':max(0,overlap),'aggregate_decode_tokens_s':sum(OUT-r['first_chunk_tokens'] for r in rs)/(max(r['last'] for r in rs)-min(r['first'] for r in rs)),'common_interval_decode_tokens_s':common_tokens/overlap if overlap>0 else None,'median_request_decode_tokens_s':st.median(r['decode_tokens_s'] for r in rs),'median_ttft_s':st.median(r['ttft_s'] for r in rs),'median_e2e_s':st.median(r['e2e_s'] for r in rs),'aggregate_e2e_output_tokens_s':c*OUT/(max(r['end'] for r in rs)-min(r['start'] for r in rs)),'preemptions_delta':preempt,'finished_requests_delta':finished,'metrics_before':before,'metrics_after':after,'metric_samples':samples,'valid':not failures,'invalid_reasons':failures,**thermal}
    with ROWS.open('a') as f:f.write(json.dumps(row)+'\n')
    print(json.dumps({k:row[k] for k in ['concurrency','repeat','attempt','phase','aggregate_decode_tokens_s','median_request_decode_tokens_s','median_ttft_s','median_e2e_s','cached_fraction','max_running','valid','invalid_reasons']}),flush=True)
    assert preempt==0,'Observed preemption; stop client benchmark'
    return row
def rows():return [json.loads(x) for x in ROWS.read_text().splitlines()] if ROWS.exists() else []
def telemetry():
    if TELEMETRY is None:return []
    result=[]
    for line in TELEMETRY.read_text().splitlines():
        try:v=json.loads(line)
        except json.JSONDecodeError:continue
        result.append({k:v[k] for k in ['at','core','hbm','limits','ecc','power_w','memory_used'] if k in v})
    return sorted(result,key=lambda v:v['at'])
def summarize():
    rr=rows();groups=[];tt=telemetry()
    for c in CONCURRENCY:
        for phase in ['cold','warm']:
            selected=[]
            for rep in range(REPEATS):
                candidates=[r for r in rr if r['concurrency']==c and r['repeat']==rep and r['phase']==phase and r['valid']]
                paired=[r for r in candidates if any(q['concurrency']==c and q['repeat']==rep and q['attempt']==r['attempt'] and q['phase']!=phase and q['valid'] for q in rr)]
                if paired:selected.append(paired[-1])
            if not selected:continue
            group={'concurrency':c,'phase':phase,'valid_repetitions':len(selected),'aggregate_decode_tokens_s':st.median(r['aggregate_decode_tokens_s'] for r in selected),'common_interval_decode_tokens_s':st.median(r['common_interval_decode_tokens_s'] for r in selected),'request_decode_tokens_s':st.median(q['decode_tokens_s'] for r in selected for q in r['requests']),'ttft_s':st.median(q['ttft_s'] for r in selected for q in r['requests']),'e2e_s':st.median(q['e2e_s'] for r in selected for q in r['requests']),'observed_p95_e2e_s':sorted(q['e2e_s'] for r in selected for q in r['requests'])[math.ceil(.95*c*len(selected))-1],'cached_fraction':sum(sum(r['cached_tokens']) for r in selected)/(c*N*len(selected)),'max_running_min':min(r['max_running'] for r in selected),'overlap_min_s':min(r['simultaneous_decode_s'] for r in selected),'cooldown_idle_total_s':sum(r['cooldown_idle_s'] for r in selected)}
            groups.append(group)
    bounded=[v for v in tt if any(r['started_at']<=v['at']<=r['ended_at'] for r in rr)]
    health={}
    if bounded:
        health={'samples':len(bounded),'max_core_c':max(v['core'] for v in bounded),'max_hbm_c':max(v['hbm'] for v in bounded),'max_memory_mib':max(float(v['memory_used'].split()[0]) for v in bounded),'ecc_first':bounded[0]['ecc'],'ecc_last':bounded[-1]['ecc'],'ecc_constant':all(v['ecc']==bounded[0]['ecc'] for v in bounded),'limits_constant_190':all(v['limits']==[190,190] for v in bounded),'max_reported_instant_power_w':max(v['power_w'] for v in bounded)}
        (ROOT/'telemetry.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in bounded))
    (ROOT/'summary.json').write_text(json.dumps({'model':MODEL,'input_tokens':N,'output_tokens':OUT,'mtp_draft_tokens':MTP_TOKENS,'declared_context_limit':CONTEXT_LIMIT,'prefix_caching_enabled_entire_run':True,'cold_method':'fresh random per-sequence cache_salt; verified0cachedtokens','groups':groups,'complete':len(groups)==len(CONCURRENCY)*2 and all(g['valid_repetitions']==REPEATS for g in groups),'invalid_cases':sum(not r['valid'] for r in rr),'health':health},indent=2))
    return groups
def main():
    guard()
    with api('/v1/models') as f:assert any(v['id']==MODEL for v in json.load(f)['data'])
    corpus='\n'.join('Record %d. The observatory logged temperature, pressure, wind direction and a unique reference number. Archive this record for later comparison.'%i for i in range(200))
    with api('/tokenize',{'model':MODEL,'prompt':corpus,'add_special_tokens':False}) as f:ids=json.load(f)['tokens']
    for c in CONCURRENCY:
        for rep in range(REPEATS):
            old=rows()
            if any(r['concurrency']==c and r['repeat']==rep and r['phase']=='warm' and r['valid'] and any(q['concurrency']==c and q['repeat']==rep and q['attempt']==r['attempt'] and q['phase']=='cold' and q['valid'] for q in old) for r in old):continue
            initial=max([r['attempt'] for r in old if r['concurrency']==c and r['repeat']==rep]+[-1])+1
            for attempt in range(initial,initial+3):
                prompts=[]
                for i in range(c):
                    offset=((i+1)*37+rep*431)%len(ids);seq=ids[offset:]+ids[:offset];prompts.append((seq*((N+len(seq)-1)//len(seq)))[:N])
                salts=[secrets.token_urlsafe(32) for _ in range(c)]
                cold=batch(c,rep,attempt,'cold',prompts,salts)
                if not cold['valid']:continue
                warm=batch(c,rep,attempt,'warm',prompts,salts)
                summarize()
                if warm['valid']:break
            else:raise RuntimeError('Cold/warm validation failed; inspect invalid_reasons and cached fractions')
    gs=summarize();assert len(gs)==len(CONCURRENCY)*2 and all(g['valid_repetitions']==REPEATS for g in gs)
    status(state='complete',groups=len(CONCURRENCY)*2,repetitions=REPEATS)

def configure(argv=None, default_input=261888, default_output=256, max_concurrency=5):
    global ROOT,URL,UUID,MODEL,GUARD_READY,LATCH,TELEMETRY,N,OUT,REPEATS,ROWS,DEADLINE,CONCURRENCY,MTP_TOKENS,CONTEXT_LIMIT
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url',default='http://127.0.0.1:8000')
    p.add_argument('--model',default='qwen4')
    p.add_argument('--gpu-uuid',required=True,help='GPU assigned to the guarded server; read-only nvidia-smi temperature query')
    p.add_argument('--guard-ready',required=True,type=Path,help='External owner-scoped runtime guard JSON with healthy=true and fresh at=Unix seconds')
    p.add_argument('--latched-stop',required=True,type=Path,help='Guard stop-latch path; benchmark refuses while it exists')
    p.add_argument('--telemetry',type=Path,help='Optional external guard JSONL for memory/temperature/ECC summary')
    p.add_argument('--out',type=Path,default=Path('results/local-run'))
    p.add_argument('--input-tokens',type=int,default=default_input)
    p.add_argument('--output-tokens',type=int,default=default_output)
    p.add_argument('--repeats',type=int,default=2)
    p.add_argument('--concurrency',type=int,nargs='+',choices=list(range(1,max_concurrency+1)),default=[1,2,3,4])
    p.add_argument('--context-limit',type=int,choices=[262144,524288],default=262144,help='Client validation limit only; does not reconfigure server or guarantee simultaneous capacity')
    p.add_argument('--mtp-tokens',type=int,default=3,help='Server configuration, recorded as metadata; this does not change the server')
    p.add_argument('--max-minutes',type=float,default=45)
    args=p.parse_args(argv)
    assert 0<args.input_tokens and 0<args.output_tokens and args.input_tokens+args.output_tokens<=args.context_limit
    assert args.repeats>0 and args.max_minutes>0
    ROOT=args.out;ROOT.mkdir(parents=True,exist_ok=True);URL=args.url.rstrip('/');UUID=args.gpu_uuid;MODEL=args.model
    GUARD_READY=args.guard_ready;LATCH=args.latched_stop;TELEMETRY=args.telemetry
    N=args.input_tokens;OUT=args.output_tokens;REPEATS=args.repeats;ROWS=ROOT/'results.jsonl'
    CONCURRENCY=sorted(set(args.concurrency));MTP_TOKENS=args.mtp_tokens;CONTEXT_LIMIT=args.context_limit;DEADLINE=time.monotonic()+args.max_minutes*60
    return args

if __name__=='__main__':
    configure()
    try:main()
    except BaseException as exc:
        summarize();status(state='failed',reason=str(exc));raise
