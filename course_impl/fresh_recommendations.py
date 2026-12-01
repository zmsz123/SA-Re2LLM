"""Fresh per-interaction calls, including action zero; fixed Basic is supplied elsewhere."""
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
import os
import uuid
import threading
import time

from re2llm_data import ROOT, MODEL, Responses, prompt_for, score


class FreshResponses:
    def __init__(self, hints, folder, max_tokens, limit=0):
        self.hints, self.folder, self.max_tokens = hints, folder, max_tokens
        self.limit, self.calls, self.client = limit, 0, None
        self.lock = threading.Lock()

    def _request(self, prompt):
        return Responses._request(self, prompt)

    def _request_with_retry(self, prompt):
        for attempt in range(10):
            try:
                return self._request(prompt)
            except Exception as error:
                status=getattr(error,'status_code',None)
                transient=(type(error).__name__ in ('APIConnectionError','APITimeoutError','RateLimitError','InternalServerError')
                           or status in (408,409,429) or isinstance(status,int) and status>=500)
                if not transient or attempt==9:raise
                with self.lock:
                    if self.calls>=self.limit:
                        raise RuntimeError('API cap reached before network retry') from None
                    # First attempts are reserved in get(); each retry consumes another slot.
                    self.calls+=1
                    delay=2**attempt
                    with (self.folder/'network_retries.jsonl').open('a',encoding='utf-8') as stream:
                        stream.write(json.dumps({'error_type':type(error).__name__,'status_code':status,
                            'next_attempt':attempt+2,'delay_seconds':delay,'reserved_requests':self.calls})+'\n')
                print(f'临时请求错误 {type(error).__name__}；{delay} 秒后自动重试（{attempt+2}/10）。',flush=True)
                time.sleep(delay)

    def get(self, pairs):
        pairs = [(sample, int(action)) for sample, action in pairs]
        if self.calls + len(pairs) > self.limit:
            raise RuntimeError(f'API cap: need {len(pairs)} fresh requests; {self.limit-self.calls} remain')
        if not pairs: return []
        if self.client is None:
            from openai import OpenAI
            envfile = ROOT/'.env'
            entries = {}
            if envfile.exists():
                for line in envfile.read_text(encoding='utf-8-sig').splitlines():
                    if '=' in line and not line.lstrip().startswith('#'):
                        k,v=line.split('=',1); entries[k.strip()]=v.strip().strip('"\'')
            secret=os.getenv('DEEPSEEK_API_KEY') or entries.get('DEEPSEEK_API_KEY')
            if not secret: raise RuntimeError('Fill DEEPSEEK_API_KEY in local .env first')
            self.client=OpenAI(api_key=secret,base_url='https://api.deepseek.com',timeout=60,max_retries=0)
        prompts=[prompt_for(s,a,self.hints) for s,a in pairs]
        batch_id=uuid.uuid4().hex
        self.folder.mkdir(parents=True,exist_ok=True)
        self.calls+=len(pairs)
        outputs=[]; failures=[]
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures=[pool.submit(self._request_with_retry,p) for p in prompts]
            for i,((sample,action),prompt,future) in enumerate(zip(pairs,prompts,futures)):
                record={'request_id':f'{batch_id}:{i}','id':sample.id,'action':action,
                        'prompt':prompt,'model_setting':MODEL,'max_tokens':self.max_tokens,
                        'mode':'fresh; never read response caches'}
                try:
                    raw=future.result()
                    record['response']=raw
                    outputs.append(dict(raw,**score(raw['text'],sample)))
                except Exception as error:
                    record['error_type']=type(error).__name__
                    failures.append(type(error).__name__)
                with (self.folder/'fresh_requests.jsonl').open('a',encoding='utf-8') as stream:
                    stream.write(json.dumps(record,ensure_ascii=False)+'\n')
        if failures:
            raise RuntimeError(f'{len(failures)} fresh requests failed; response evidence saved, no batch update')
        return outputs


class Recommendations:
    def __init__(self,hints,protocol,limit,folder):
        self.rule,self.limit=protocol['retry'],limit
        self.first=FreshResponses(hints,folder,self.rule['first_max_tokens'])
        self.retry=FreshResponses(hints,folder,self.rule['retry_max_tokens'])

    @property
    def calls(self):return self.first.calls+self.retry.calls

    def get(self,pairs,basic):
        # Even action 0 is a fresh recommendation, as in the author's GPTenv.step.
        self.first.limit=self.limit-self.retry.calls
        results=self.first.get(pairs)
        invalid=[(i,replace(s,prompt=s.prompt+self.rule['instruction']),a)
                 for i,((s,a),r) in enumerate(zip(pairs,results))
                 if r['finish']!='stop' or r['valid_slots']!=10]
        self.retry.limit=self.limit-self.first.calls
        fixed=self.retry.get([(s,a) for _,s,a in invalid])
        for (i,_,_),r in zip(invalid,fixed):results[i]=r
        for r in results:
            complete_numbered_list=(len(r.get('invalid_positions',[]))==10 and
                all(x['reason']!='missing' for x in r['invalid_positions']))
            if r['finish']=='stop' and r['valid_slots']==0 and complete_numbered_list:
                r['recommendation_status']='complete numbered list, no valid candidates; scored as model error'
        if any(r['finish']!='stop' or (r['valid_slots']==0 and
               'recommendation_status' not in r) for r in results):
            raise RuntimeError('Unresolved fresh generation; no PPO update; rerunning will make new requests')
        return results
