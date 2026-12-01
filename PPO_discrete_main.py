import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'course_impl'))
from re2llm_data import load_assets
from fresh_recommendations import Recommendations
from replaybuffer import ReplayBuffer
from ppo_discrete import PPO_discrete, DEVICE


class GPTenv:
    """Official shuffled-session reset/step contract; current data and API adapters."""
    def __init__(self,args,api,split_name):
        folder=ROOT/'artifacts/original_re2llm'
        split=json.loads((folder/'split.json').read_text(encoding='utf-8'))
        _,_,data,_=load_assets()
        lookup={s.id:s for s in data['train']}
        self.ids=split[split_name]
        self.samples={i:lookup[i] for i in self.ids}
        name='basic_train_final.json' if split_name=='train' else 'basic_validation_final.json'
        basic=json.loads((folder/name).read_text(encoding='utf-8'))
        cache=torch.load(folder/'mean_states.pt',map_location='cpu',weights_only=True)
        if any(x['split_asset_digest']!=split['asset_digest'] for x in (basic,cache)):
            raise RuntimeError('Input versions differ')
        self.basic={r['id']:r for r in basic['records']}
        self.states={i:v.numpy() for i,v in zip(cache['ids'],cache['states'])}
        if set(self.basic)!=set(self.ids):raise RuntimeError('Basic IDs differ')
        self.shufflelist=list(self.ids)
        self.count=None;self.state=None;self.api=api;self.records=[]
        self.observation_space=SimpleNamespace(shape=(768,))
        self.action_space=SimpleNamespace(n=21)
        self._max_episode_steps=len(self.ids)

    def reset(self):
        random.shuffle(self.shufflelist)
        self.count=0
        self.state=self.states[self.shufflelist[0]]
        return self.state

    def step(self,action):
        action=int(action)
        ident=self.shufflelist[self.count]
        output=self.api.get([(self.samples[ident],action)],self.basic)[0]
        reward=output['NDCG@10']-self.basic[ident]['NDCG@10']
        self.last_record={'id':ident,'action':action,'reward':reward,
          'metrics':{m:output[m] for m in ('HR@5','HR@10','NDCG@5','NDCG@10')}}
        self.records.append(self.last_record)
        self.count+=1;done=self.count==self._max_episode_steps
        if not done:self.state=self.states[self.shufflelist[self.count]]
        return self.state,reward,done,None


def evaluate_policy(env,agent):
    records=[];rewards=[]
    for _ in range(3):  # Author's three evaluation passes, independent validation sessions.
        s=env.reset();done=False;episode_reward=0
        while not done:
            a=agent.evaluate(s)
            s_,r,done,_=env.step(a)
            episode_reward+=r;s=s_
            records.append(env.last_record)
        rewards.append(episode_reward)
    return float(np.mean(rewards)),{m:float(np.mean([r['metrics'][m] for r in records]))
        for m in ('HR@5','HR@10','NDCG@5','NDCG@10')},records


def main(args,number,seed):
    if args.dataset!='movie':raise ValueError('This adapter supports Movie only')
    if args.max_train_steps<32 or args.max_train_steps%32 or args.evaluate_freq<1:
        raise ValueError('Positive multiple-of-32 training budget and positive evaluation frequency required')
    if args.api_limit<0 or args.stop_after is not None and (args.stop_after<32 or args.stop_after%32):
        raise ValueError('Invalid API limit or stop-after (multiple of 32 required)')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(4)
    hp=(ROOT/args.hints_path).resolve();hints=json.loads(hp.read_text(encoding='utf-8'))
    if len(hints)!=21 or hints[0]!='' or any(not isinstance(h,str) or not h.strip() for h in hints[1:]):
        raise ValueError('Require 20 Hints plus empty action 0')
    hh=hashlib.sha256(hp.read_bytes()).hexdigest()
    folder=ROOT/'artifacts/original_re2llm'
    run=folder/f'author_entry_fresh_seed{seed}_steps{args.max_train_steps}_{hh[:12]}'
    basic=json.loads((folder/'basic_train_final.json').read_text(encoding='utf-8'))
    api=Recommendations(hints,basic,args.api_limit,run)
    env=GPTenv(args,api,'train');env_evaluate=GPTenv(args,api,'validation')
    args.state_dim=768;args.action_dim=21;args.max_episode_steps=env._max_episode_steps
    agent=PPO_discrete(args)
    s=env.states[env.ids[0]];a,lp=agent.choose_action(s)
    with torch.no_grad():p=agent.actor(torch.as_tensor(s).reshape(1,768)).cpu().numpy()[0]
    if not np.isclose(p.sum(),1) or not np.isclose(lp,np.log(p[a]),atol=1e-5):
        raise RuntimeError('Action/logprob mismatch')
    print(f'官方入口适配：训练 {len(env.ids)}，验证 {len(env_evaluate.ids)}；原始 BERT 均值状态。',flush=True)
    print(f'总步数预算 {args.max_train_steps}；初始学习率 {args.lr_a}；线性衰减={args.use_lr_decay}；Hint库：{hp}',flush=True)
    print('固定 Basic；每次重新请求，含空 Hint；不读取推荐缓存。',flush=True)
    if args.check:
        print('离线检查通过；未调用 API、未训练、未创建新实验。');return
    torch.manual_seed(seed);agent=PPO_discrete(args)
    run.mkdir(parents=True,exist_ok=True)
    paths=[Path(__file__),ROOT/'upstream/ppo_discrete.py',ROOT/'upstream/replaybuffer.py',
        ROOT/'course_impl/re2llm_data.py',ROOT/'course_impl/fresh_recommendations.py',
        folder/'split.json',folder/'mean_states.pt',folder/'basic_train_final.json',folder/'basic_validation_final.json']
    config={k:v for k,v in vars(args).items() if k not in ('api_limit','stop_after','check','hints_path')}
    protocol={'config':config,'hints':hints,'hint_hash':hh,
      'signatures':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
      'scope':'Official loop structure; fixed Basic, fresh requests; DeepSeek; 400/96 split',
      'differences':['Already documented device/action-probability corrections',
        'Frozen BERT mean states and verified 400-session training split',
        'Independent validation instead of author train-data evaluation; three passes retained',
        'Current parser and one format retry; explicit API cap/checkpoints/raw response log']}
    checkpoint=run/'latest.pt';replay_buffer=ReplayBuffer(args)
    total_steps=0;last_eval=0;best=float('-inf');logs=[];pending=[]
    if checkpoint.exists():
        saved=torch.load(checkpoint,map_location=DEVICE,weights_only=False)
        if saved['protocol']!=protocol:
            # Permit only the documented serialization fix; compare all other protocol fields exactly.
            fix_path=ROOT/'provenance/json_action_fix.json'
            previous=json.loads(json.dumps(saved['protocol']))
            fix=json.loads(fix_path.read_text(encoding='utf-8')) if fix_path.exists() else {'files':{}}
            for name,change in fix['files'].items():
                key=name if name in previous['signatures'] else name.replace('/',chr(92))
                if (previous['signatures'].get(key) in [change['old_sha256']]+change.get('compatible_previous_sha256',[])
                        and protocol['signatures'].get(key)==change.get('new_sha256')):
                    previous['signatures'][key]=change['new_sha256']
            if previous!=protocol:raise RuntimeError('Protocol changed beyond documented JSON fix; refusing to mix runs')
            print('允许恢复：已记录的输出处理修正；训练超参数和已有权重不变。',flush=True)
        agent.actor.load_state_dict(saved['actor']);agent.critic.load_state_dict(saved['critic'])
        agent.optimizer_actor.load_state_dict(saved['actor_optimizer']);agent.optimizer_critic.load_state_dict(saved['critic_optimizer'])
        total_steps,last_eval,best,logs,pending=[saved[k] for k in ('total_steps','last_eval','best','logs','pending')]
        replay_buffer.__dict__.update(saved['buffer'])
        env.shufflelist=saved['order'];env.count=saved['cursor']
        if env.count is not None:env.state=env.states[env.shufflelist[min(env.count,len(env.ids)-1)]]
        random.setstate(saved['random_rng']);np.random.set_state(saved['numpy_rng']);torch.set_rng_state(saved['torch_rng'].cpu())
        if torch.cuda.is_available():torch.cuda.set_rng_state_all(saved['cuda_rng'])
        print('恢复训练：',total_steps,flush=True)

    def persist():
        payload={'protocol':protocol,'actor':agent.actor.state_dict(),'critic':agent.critic.state_dict(),
          'actor_optimizer':agent.optimizer_actor.state_dict(),'critic_optimizer':agent.optimizer_critic.state_dict(),
          'total_steps':total_steps,'last_eval':last_eval,'best':best,'logs':logs,'pending':pending,
          'buffer':vars(replay_buffer),'order':env.shufflelist,'cursor':env.count,
          'random_rng':random.getstate(),'numpy_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),
          'cuda_rng':torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}
        temp=checkpoint.with_suffix('.tmp');torch.save(payload,temp);temp.replace(checkpoint)
        (run/'training_log.json').write_text(json.dumps(logs,ensure_ascii=False,indent=2),encoding='utf-8')

    def validate():
        nonlocal best,last_eval
        persist()
        reward,metrics,records=evaluate_policy(env_evaluate,agent)
        result={'steps':total_steps,'metrics':metrics,'mean_episode_reward':reward,'records':records}
        (run/f'validation_{total_steps}.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        if metrics['NDCG@10']>best:
            best=metrics['NDCG@10']
            torch.save({'actor':agent.actor.state_dict(),'critic':agent.critic.state_dict(),
                'steps':total_steps,'metrics':metrics,'protocol':protocol},run/'best.pt')
        last_eval=total_steps;persist()
        print('验证集：',metrics,flush=True)

    (run/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    persist()
    end=min(args.max_train_steps,total_steps+args.stop_after) if args.stop_after else args.max_train_steps
    try:
        if total_steps and total_steps%args.evaluate_freq==0 and last_eval!=total_steps:validate()
        while total_steps<end:
            s=env.reset() if env.count is None or env.count==env._max_episode_steps else env.state
            episode_steps=env.count;done=False
            while not done and total_steps<end:
                episode_steps+=1
                a,a_logprob=agent.choose_action(s)
                s_,r,done,_=env.step(a)
                dw=bool(done and episode_steps!=args.max_episode_steps)
                replay_buffer.store(s,a,a_logprob,r,s_,dw,done)
                pending.append(env.last_record);s=s_;total_steps+=1
                if replay_buffer.count==args.batch_size:
                    agent.update(replay_buffer,total_steps)
                    record={'steps':total_steps,'sample_ids':[x['id'] for x in pending],
                      'actions':[x['action'] for x in pending],'rewards':[x['reward'] for x in pending],
                      'new_api_requests_this_invocation':api.calls,**agent.last_update}
                    logs.append(record);pending=[];replay_buffer.count=0;persist()
                    print(f'PPO更新 {total_steps}/{args.max_train_steps}；平均奖励 {np.mean(record["rewards"]):+.4f}；新请求 {api.calls}。',flush=True)
                if total_steps%args.evaluate_freq==0 and last_eval!=total_steps:validate()
        persist()
    except RuntimeError as error:
        print('暂停：',str(error),'；已提交步数以 latest.pt 为准；未提交交互在恢复时重新请求。',flush=True)
    print('本次新请求：',api.calls,'；目录：',run,flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser("Hyperparameter Setting for Re2LLM")
    parser.add_argument("--max_train_steps", type=int, default=int(5e5), help=" Maximum number of training steps")
    parser.add_argument("--evaluate_freq", type=float, default=1e3, help="Evaluate the policy every 'evaluate_freq' steps")
    parser.add_argument("--save_freq", type=int, default=1e2, help="Save frequency")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size")
    parser.add_argument("--mini_batch_size", type=int, default=32, help="Minibatch size")
    parser.add_argument("--hidden_width", type=int, default=64, help="The number of neurons in hidden layers of the neural network")
    parser.add_argument("--lr_a", type=float, default=3e-4, help="Learning rate of actor")
    parser.add_argument("--lr_c", type=float, default=3e-4, help="Learning rate of critic")
    parser.add_argument("--gamma", type=float, default=0.999, help="Discount factor")
    parser.add_argument("--lamda", type=float, default=0.95, help="GAE parameter")
    parser.add_argument("--epsilon", type=float, default=0.05, help="PPO clip parameter")
    parser.add_argument("--K_epochs", type=int, default=10, help="PPO parameter")
    parser.add_argument("--use_adv_norm", type=bool, default=True, help="advantage normalization")
    parser.add_argument("--use_state_norm", type=bool, default=True, help="state normalization")
    parser.add_argument("--use_reward_norm", type=bool, default=False, help="reward normalization")
    parser.add_argument("--use_reward_scaling", type=bool, default=True, help="reward scaling")
    parser.add_argument("--entropy_coef", type=float, default=0.01, help="policy entropy")
    parser.add_argument("--use_lr_decay", type=bool, default=True, help="learning rate Decay")
    parser.add_argument("--use_grad_clip", type=bool, default=True, help="Gradient clip")
    parser.add_argument("--use_orthogonal_init", type=bool, default=True, help="orthogonal initialization")
    parser.add_argument("--set_adam_eps", type=float, default=True, help="set Adam epsilon=1e-5")
    parser.add_argument("--use_tanh", type=float, default=True, help="tanh activation function")
    parser.add_argument("--savedir", type=str, default='test_model', help="name-saved-model")
    parser.add_argument("--dataset", type=str, default='movie', help="movie or game")

    parser.add_argument('--check', action='store_true')
    parser.add_argument('--api-limit', type=int, default=0)
    parser.add_argument('--stop-after', type=int)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--hints-path', default='upstream/movie/hints.json')
    args = parser.parse_args()
    env_index = 1
    main(args, number=1, seed=args.seed)
