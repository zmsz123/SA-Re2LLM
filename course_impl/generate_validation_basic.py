"""Generate validation Basic results using the frozen training response policy."""
import argparse
import json
from dataclasses import replace

from re2llm_data import ROOT, Responses, load_assets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--api-limit', type=int, default=0, help='Total new first-pass plus retry calls')
    args = parser.parse_args()
    folder = ROOT / 'artifacts' / 'original_re2llm'
    split = json.loads((folder / 'split.json').read_text(encoding='utf-8'))
    protocol = json.loads((folder / 'basic_train_final.json').read_text(encoding='utf-8'))
    if protocol['split_asset_digest'] != split['asset_digest']:
        raise ValueError('Training Basic and split do not match')
    _, hints, data, _ = load_assets()
    lookup = {s.id: s for s in data['train']}
    samples = [lookup[i] for i in split['validation']]
    if set(split['validation']) & set(split['train']):
        raise ValueError('Training/validation overlap')
    rule = protocol['retry']
    first_api = Responses(hints, limit=args.api_limit, workers=2, max_tokens=rule['first_max_tokens'])
    print(f'验证集 Basic：{len(samples)} 条；首次请求中，完成后显示统计……', flush=True)
    first = first_api.get([(s, 0) for s in samples])
    bad = [s for s, r in zip(samples, first) if r['valid_slots'] != 10 or r['finish'] != 'stop']
    initial = [dict(r, id=s.id, target=s.label) for s, r in zip(samples, first)]
    (folder / 'basic_validation_first.json').write_text(
        json.dumps(initial, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'首次完成；需规范重试 {len(bad)} 条。', flush=True)
    retry_api = Responses(hints, limit=args.api_limit-first_api.calls, workers=2,
                          max_tokens=rule['retry_max_tokens'])
    fixed = retry_api.get([(replace(s, prompt=s.prompt+rule['instruction']), 0) for s in bad])
    retry_by_id = {s.id: r for s, r in zip(bad, fixed)}
    records = [dict(retry_by_id.get(s.id, r), id=s.id, target=s.label, retried=s.id in retry_by_id)
               for s, r in zip(samples, first)]
    unresolved = [r['id'] for r in records if r['finish'] != 'stop' or not r['valid_slots']]
    summary = {metric: sum(r[metric] for r in records)/len(records)
               for metric in ('HR@5', 'HR@10', 'NDCG@5', 'NDCG@10')}
    output = folder / 'basic_validation_final.json'
    output.write_text(json.dumps({'policy': protocol['policy'], 'retry': rule, 'split': 'validation',
        'split_asset_digest': split['asset_digest'], 'action': 0, 'original_records': initial,
        'retry_records': [dict(r, id=s.id) for s, r in zip(bad, fixed)], 'records': records,
        'unresolved_generation': unresolved, 'ready': not unresolved, 'summary': summary,
        'new_calls': first_api.calls+retry_api.calls}, ensure_ascii=False, indent=2), encoding='utf-8')
    print('验证集 Basic 完成：', len(records))
    print('完整有效 Top-10：', sum(r['valid_slots'] == 10 and r['finish'] == 'stop' for r in records))
    print('仍需检查的生成失败：', len(unresolved))
    for metric, value in summary.items():
        print(f'{metric}: {value:.4f}')
    if unresolved:
        print('上述分数为暂算值，生成失败不能直接当作可靠奖励基准。')
    print('新增 API 请求：', first_api.calls+retry_api.calls)
    print('未更新模型参数；这些是验证集 Basic 分数，不是测试结果。')
    print('结果：', output)
    first_api.db.close()
    retry_api.db.close()


if __name__ == '__main__':
    main()
