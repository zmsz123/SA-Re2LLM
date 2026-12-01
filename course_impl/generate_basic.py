"""Generate Basic recommendations for the frozen training split, without PPO."""
import argparse
import json

from re2llm_data import ROOT, Responses, load_assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=10)
    parser.add_argument('--api-limit', type=int, default=0)
    parser.add_argument('--max-tokens', type=int, default=1024)
    args = parser.parse_args()
    folder = ROOT / 'artifacts' / 'original_re2llm'
    manifest = json.loads((folder / 'split.json').read_text(encoding='utf-8'))
    _, hints, data, _ = load_assets()
    by_id = {s.id: s for s in data['train']}
    if not 1 <= args.count <= len(manifest['train']):
        parser.error('count must be within the training split size')
    samples = [by_id[i] for i in manifest['train'][:args.count]]
    api = Responses(hints, limit=args.api_limit, workers=2, max_tokens=args.max_tokens)
    results = api.get([(s, 0) for s in samples])
    records = [dict(r, id=s.id, target=s.label) for s, r in zip(samples, results)]
    output = folder / f'basic_train_first_{args.count}_tokens{args.max_tokens}.json'
    output.write_text(json.dumps({'split': 'train', 'action': 0, 'max_tokens': args.max_tokens, 'records': records,
                                  'new_calls': api.calls}, ensure_ascii=False, indent=2), encoding='utf-8')
    issues = [r for r in records if r['valid_slots'] != 10 or r['finish'] != 'stop']
    issues_path = output.with_name(output.stem + '_issues.json')
    issues_path.write_text(json.dumps(issues, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Basic 无 Hint 推荐：完成 {len(records)} 条；没有训练 PPO。')
    print('完整有效 Top-10：', sum(r['valid_slots'] == 10 for r in records), '/', len(records))
    print('触及输出长度限制：', sum(r['finish'] == 'length' for r in records))
    for metric in ('HR@5', 'HR@10', 'NDCG@5', 'NDCG@10'):
        print(f'{metric}：{sum(r[metric] for r in records)/len(records):.4f}')
    print('注意：这是训练集的小批检查结果，不是测试集成绩。')
    print('新增 API 请求：', api.calls)
    print('完整结果：', output)
    print('异常明细（原始回答与无效位置）：', issues_path)
    api.db.close()


if __name__ == '__main__':
    main()
