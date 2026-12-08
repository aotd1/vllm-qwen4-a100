#!/usr/bin/env python3
"""Cold-only varied-task screen, matching the published fixture batches."""
import json
import secrets
import statistics as st
import http_matrix as m

TASKS=[
 'Write a Python function that merges overlapping half-open time intervals. Return sorted nonoverlapping intervals, reject backwards intervals, explain boundary cases, and provide four useful examples. Explain your reasoning and then provide the complete implementation.',
 'На русском языке предложи план миграции небольшой службы с одного сервера на другой без потери данных. Есть PostgreSQL, очередь заданий и HTTP API. Разбери порядок действий, согласованность, проверку результата и откат. Укажи конкретные критерии принятия решения.',
 'A tank initially contains 120 litres of salt water with 6 kg of salt. Fresh water enters at 4 litres per minute and well-mixed water leaves at 3 litres per minute. Derive the amount and concentration of salt after 30 minutes. Explain every modelling assumption and verify the result by differentiating.',
 'Design a bounded in-memory LRU cache with TTL expiration for a multithreaded web service. Explain the data structures, locking, complexity, eviction rules, and how you would test races. Give pseudocode and describe two failure scenarios.'
]
def tokenize(s):
 with m.api('/tokenize',{'model':m.MODEL,'prompt':s,'add_special_tokens':False}) as f:return json.load(f)['tokens']
def main():
 m.__doc__=__doc__
 m.configure(default_input=8192,default_output=512,max_concurrency=4);m.guard()
 corpus='\n'.join('Record %d. The observatory logged temperature, pressure, wind direction and a unique reference number. Archive this record for later comparison.'%i for i in range(200))
 ids=tokenize(corpus);prompts=[]
 for i,task in enumerate(TASKS):
  tail=tokenize('\n\nThe records above are background data. Now complete the following independent task.\nQuestion: '+task+'\nAnswer:')
  n=m.N-len(tail);assert n>0
  offset=(i+1)*37;seq=ids[offset:]+ids[:offset]
  prompts.append((seq*((n+len(seq)-1)//len(seq)))[:n]+tail)
 for c in m.CONCURRENCY:
  for rep in range(m.REPEATS):
   if any(r['concurrency']==c and r['repeat']==rep and r['valid'] for r in m.rows()):continue
   shift=rep%len(prompts);rotated=prompts[shift:]+prompts[:shift]
   r=m.batch(c,rep,0,'cold',rotated[:c],[secrets.token_urlsafe(32) for _ in range(c)])
   assert r['valid'],r['invalid_reasons']
 rows=m.rows();groups=[]
 for c in m.CONCURRENCY:
  rr=[r for r in rows if r['concurrency']==c and r['valid']];assert len(rr)==m.REPEATS
  groups.append({'concurrency':c,'runs':len(rr),'aggregate_decode_tokens_s':st.median(r['aggregate_decode_tokens_s'] for r in rr),'request_decode_tokens_s':st.median(q['decode_tokens_s'] for r in rr for q in r['requests']),'ttft_s':st.median(q['ttft_s'] for r in rr for q in r['requests']),'e2e_s':st.median(q['e2e_s'] for r in rr for q in r['requests']),'min_max_running':min(r['max_running'] for r in rr),'min_overlap_s':min(r['simultaneous_decode_s'] for r in rr),'preemptions':sum(r['preemptions_delta'] for r in rr)})
 counters={k:sum(r['metrics_after'].get(k,0)-r['metrics_before'].get(k,0) for r in rows) for k in ['spec_decode_num_draft_tokens_total','spec_decode_num_accepted_tokens_total']}
 result={'complete':True,'model':m.MODEL,'input_tokens':m.N,'output_tokens':m.OUT,'mtp_draft_tokens':m.MTP_TOKENS,'method':'Two fixed fixture batches by default; task order rotates. These are not identical-prompt statistical repetitions. Cold cache only.','groups':groups,'speculative_counters':counters,'acceptance':counters['spec_decode_num_accepted_tokens_total']/counters['spec_decode_num_draft_tokens_total'] if counters['spec_decode_num_draft_tokens_total'] else None}
 (m.ROOT/'summary.json').write_text(json.dumps(result,indent=2));m.status(state='complete')
if __name__=='__main__':main()
