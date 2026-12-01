"""Cache original mean-pooled BERT states for training and validation only."""
import argparse
import hashlib
import json

from re2llm_data import ROOT, load_assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads', type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('threads must be positive')
    import torch
    from re2llm_agent import encode_items
    torch.set_num_threads(args.threads)
    folder = ROOT / 'artifacts' / 'original_re2llm'
    split = json.loads((folder / 'split.json').read_text(encoding='utf-8'))
    titles, _, data, _ = load_assets()
    lookup = {s.id: s for s in data['train']}
    ids = split['train'] + split['validation']
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate IDs across train and validation')
    samples = [lookup[i] for i in ids]
    print(f'准备原版 BERT 均值状态：训练 {len(split["train"])}、验证 {len(split["validation"])} 条。', flush=True)
    print('仅使用历史电影；不编码目标电影或候选列表，不调用 DeepSeek。', flush=True)
    vectors = encode_items(titles, samples)
    states = torch.stack([torch.stack([vectors[i] for i in s.history]).mean(0) for s in samples])
    if states.shape != (len(ids), 768) or not torch.isfinite(states).all():
        raise ValueError('Unexpected or non-finite BERT states')
    path = folder / 'mean_states.pt'
    payload = {'ids': ids, 'states': states.detach().cpu(),
               'history_lengths': [len(s.history) for s in samples],
               'split_asset_digest': split['asset_digest'],
               'method': 'frozen-BERT-masked-token-mean-then-session-mean',
               'encoder_source_sha256': hashlib.sha256((ROOT / 'course_impl' / 're2llm_agent.py').read_bytes()).hexdigest()}
    temporary = path.with_suffix('.tmp')
    torch.save(payload, temporary)
    temporary.replace(path)
    print('状态形状：', tuple(states.shape))
    print('数值检查通过；BERT 冻结，没有训练 Actor/Critic。')
    print('保存：', path)


if __name__ == '__main__':
    main()
