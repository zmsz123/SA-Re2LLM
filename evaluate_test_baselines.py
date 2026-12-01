"""Frozen Basic and original PPO evaluation on the fixed held-out Movie test split."""
import argparse
from collections import Counter
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'course_impl'))
from re2llm_data import Responses, load_assets, ROOT, MODEL
from fresh_recommendations import FreshResponses, Recommendations as FreshRecommendations
from ppo_discrete import Actor
from train_cached import Recommendations


def dump(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    temp.replace(path)


def summarize(records):
    if not records:raise ValueError('Empty evaluation set')
    metrics={m:sum(r[m] for r in records)/len(records) for m in ('HR@5','HR@10','NDCG@5','NDCG@10')}
    metrics['full_top10_rate']=sum(r['valid_slots']==10 for r in records)/len(records)
    return metrics


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--api-limit',type=int,default=0)
    cli.add_argument('--run-dir',type=Path,help='Training directory containing best.pt and validation reports')
    cli.add_argument('--fresh',action='store_true',help='Request new recommendations for both Basic and PPO')
    cli.add_argument('--output-dir',type=Path,help='Write results to this directory instead of the default')
    cli.add_argument('--plan',action='store_true',help='Freeze protocol and model without BERT inference or API calls')
    args=cli.parse_args()
    torch.set_num_threads(4)
    folder=ROOT/'artifacts'/'original_re2llm'
    run=args.run_dir.resolve() if args.run_dir else folder/'official_seed2026_steps3200'
    output=run/'test_evaluation' if args.run_dir else folder/'evaluation_original_ppo'
    if args.fresh:
        output=output.with_name(output.name+'_fresh')
    if args.output_dir:
        output=args.output_dir.resolve()
        if output.exists() and any(output.iterdir()):
            cli.error('--output-dir must be empty to keep evaluation results separate')
    output.mkdir(parents=True,exist_ok=True)
    split=json.loads((folder/'split.json').read_text(encoding='utf-8'))
    training_basic=json.loads((folder/'basic_train_final.json').read_text(encoding='utf-8'))
    titles,hints,data,_=load_assets()
    ids=split['test']
    lookup={s.id:s for s in data['test']}
    if len(ids)!=len(set(ids)) or set(ids)!=set(lookup):raise ValueError('Test IDs mismatch')
    if training_basic['split_asset_digest']!=split['asset_digest']:raise ValueError('Basic protocol mismatch')
    known_histories={s.history for s in data['train']}
    if any(lookup[i].history in known_histories for i in ids):raise ValueError('Overlapping test histories')
    samples=[lookup[i] for i in ids]
    # Selection uses validation reports only, not labels or metrics from this test run.
    validations=[json.loads(p.read_text(encoding='utf-8')) for p in run.glob('validation_*.json')]
    chosen=max(sorted(validations,key=lambda d:d['steps']),key=lambda d:d['metrics']['NDCG@10'])
    selected=torch.load(run/'best.pt',map_location='cpu',weights_only=True)
    if selected['steps']!=chosen['steps'] or selected['metrics']!=chosen['metrics']:
        raise ValueError('best.pt does not match the validation-only selection')
    if args.run_dir and selected['protocol']['hints']!=hints:
        raise ValueError('Checkpoint and test evaluator use different Hint actions')
    signature={'sample_ids':ids,'model':MODEL,'state_mode':'raw frozen BERT mean',
        'split_asset_digest':split['asset_digest'],'checkpoint_step':selected['steps'],
        'checkpoint_sha256':hashlib.sha256((run/'best.pt').read_bytes()).hexdigest(),
        'validation_metrics':chosen['metrics'],'retry':training_basic['retry'],
        'test_input_sha256':hashlib.sha256(json.dumps([(s.id,s.history,s.candidates,s.prompt,s.label)
            for s in samples],ensure_ascii=False).encode()).hexdigest(),
        'source_hashes':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT/'course_impl'/'re2llm_data.py',ROOT/'course_impl'/'re2llm_agent.py',
                      ROOT/'upstream'/'ppo_discrete.py',ROOT/'upstream'/'train_cached.py')},
        'selection_rule':'Maximum validation NDCG@10; earliest checkpoint for tied validation scores',
        'scope':'Held-out Basic and self-trained original PPO test; frozen protocol, no training'}
    if args.fresh:
        signature['response_mode']='fresh API calls for Basic and PPO'
    manifest=output/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8'))!=signature:
        raise ValueError('Frozen test protocol differs; refusing to silently replace it')
    if not manifest.exists():
        dump(manifest,signature)
        torch.save({'actor':selected['actor'],'steps':selected['steps'],'metrics':selected['metrics']},
                   output/'frozen_actor.pt')
    if not (output/'frozen_actor.pt').exists():raise ValueError('Frozen Actor file is missing')
    print(f'已固定：原版验证最优 {selected["steps"]} 步；测试 {len(samples)} 条；Basic 与 PPO 同一协议。',flush=True)
    if args.plan:
        print('仅冻结模型和测试清单；没有 BERT 推理、API 调用或参数更新。')
        print('清单：',manifest)
        return
    rule=training_basic['retry']
    def basic_client(limit,max_tokens):
        if args.fresh:
            return FreshResponses(hints,output,max_tokens,limit=limit)
        return Responses(hints,limit=limit,workers=2,max_tokens=max_tokens)

    first_api=basic_client(args.api_limit,rule['first_max_tokens'])
    print('重新请求测试 Basic……' if args.fresh else '生成/读取测试 Basic……',flush=True)
    first=first_api.get([(s,0) for s in samples])
    dump(output/'basic_first.json',[dict(r,id=s.id) for s,r in zip(samples,first)])
    bad=[s for s,r in zip(samples,first) if r['finish']!='stop' or r['valid_slots']!=10]
    retry_api=basic_client(args.api_limit-first_api.calls,rule['retry_max_tokens'])
    fixed=retry_api.get([(replace(s,prompt=s.prompt+rule['instruction']),0) for s in bad])
    retried={s.id:r for s,r in zip(bad,fixed)}
    basic=[dict(retried.get(s.id,r),id=s.id,target=s.label,retried=s.id in retried) for s,r in zip(samples,first)]
    failures=[r['id'] for r in basic if r['finish']!='stop' or r['valid_slots']==0]
    dump(output/'basic.json',{'records':basic,'unresolved_generation':failures,'summary':summarize(basic)})
    if failures:
        raise RuntimeError(f'{len(failures)} unresolved Basic generation failures; saved for inspection. '
                           'Do not remove test samples or count unavailable generations as reliable zero scores.')
    from re2llm_agent import encode_items
    vectors=encode_items(titles,samples)
    states=torch.stack([torch.stack([vectors[i] for i in s.history]).mean(0) for s in samples])
    if states.shape!=(len(samples),768) or not torch.isfinite(states).all():raise ValueError('Invalid test states')
    torch.save({'ids':ids,'states':states,'manifest':signature},output/'mean_states.pt')
    actor=Actor(SimpleNamespace(state_dim=768,hidden_width=64,action_dim=21,use_tanh=True,use_orthogonal_init=False))
    frozen=torch.load(output/'frozen_actor.pt',map_location='cpu',weights_only=True)
    actor.load_state_dict(frozen['actor'],strict=True)
    actor.eval()
    with torch.no_grad():probabilities=actor(states).cpu()
    actions=probabilities.argmax(-1).tolist()
    print('原版测试动作分布：',dict(Counter(actions)),flush=True)
    remaining=args.api_limit-first_api.calls-retry_api.calls
    if args.fresh:
        api=FreshRecommendations(hints,training_basic,remaining,output)
    else:
        api=Recommendations(hints,training_basic,remaining)
    predictions=api.get(list(zip(samples,actions)),{r['id']:r for r in basic})
    records=[dict(r,id=s.id,target=s.label,action=a,hint=hints[a],probabilities=probabilities[j].tolist())
             for j,(s,a,r) in enumerate(zip(samples,actions,predictions))]
    result={'manifest':signature,'basic':{'summary':summarize(basic),'records':basic},
            'original_ppo':{'summary':summarize(records),'records':records,'action_counts':dict(Counter(actions))},
            'new_calls':first_api.calls+retry_api.calls+api.calls}
    dump(output/'results.json',result)
    lines=['# 固定测试集基线结果','',f'原版检查点：{selected["steps"]} 步（仅依据验证集选择）。测试会话：{len(samples)} 条。','',
           '| 方法 | HR@5 | HR@10 | NDCG@5 | NDCG@10 | 完整有效 Top-10 比例 |',
           '|---|---:|---:|---:|---:|---:|']
    for name,key in [('Basic','basic'),('原版 PPO','original_ppo')]:
        row=result[key]['summary']
        lines.append('| '+name+' | '+' | '.join(f'{row[m]:.4f}' for m in
                     ('HR@5','HR@10','NDCG@5','NDCG@10','full_top10_rate'))+' |')
    lines+=['',f'原版动作分布：{dict(Counter(actions))}。','',
            '采用公开 Movie 样例的固定测试子集与替代 DeepSeek 主干；不与论文绝对数值直接等同。',
            '后续模型选择、预处理拟合与调参仍只使用训练/验证数据。']
    (output/'results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('测试集 Basic：',result['basic']['summary'])
    print('测试集原版 PPO：',result['original_ppo']['summary'])
    print('新增 API 请求：',result['new_calls'])
    print('没有训练或修改 Actor/Critic。结果：',output/'results.json')
    if not args.fresh:
        first_api.db.close();retry_api.db.close();api.first.db.close();api.retry.db.close()


if __name__=='__main__':
    main()
