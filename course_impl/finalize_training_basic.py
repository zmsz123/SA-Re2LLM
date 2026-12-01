"""Freeze the repaired Basic cache, keeping genuine recommendation errors in all 400 rows."""
import hashlib
import json

from re2llm_data import ROOT, load_assets, score


def main():
    folder = ROOT / 'artifacts' / 'original_re2llm'
    source = folder / 'basic_train_400_repaired.json'
    original = json.loads(source.read_text(encoding='utf-8'))
    split = json.loads((folder / 'split.json').read_text(encoding='utf-8'))
    _, _, data, _ = load_assets()
    samples = {s.id: s for s in data['train']}
    indexed = {r['id']: r for r in original['records']}
    if len(indexed) != len(original['records']) or set(indexed) != set(split['train']):
        raise ValueError('Basic rows must match the 400 training IDs exactly once')
    records = []
    for ident in split['train']:
        row = indexed[ident]
        if row['finish'] != 'stop':
            raise ValueError(f'Unresolved generation failure: {ident}; not a reliable reward baseline')
        records.append(dict(row, **score(row['text'], samples[ident])))
    result = {'policy': 'all-400-one-format-retry-invalid-only-v1',
              'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
              'split_asset_digest': split['asset_digest'],
              'recommendation_errors': 'Unmatched and duplicate positions stay invalid; never compact ranks or guess titles.',
              'generation_failures': 'Empty responses, API errors and length stops require the fixed formatting retry; '
                                     'if still unsuccessful, mark as unavailable rather than a zero reward.',
              'retry': {'first_max_tokens': 1024, 'retry_max_tokens': 2048, 'maximum_retries': 1,
                        'instruction': original['retry_instruction'],
                        'selection': 'Validity only, never target rank or NDCG; identical for Basic and Hint outputs.'},
              'records': records,
              'summary': {m: sum(r[m] for r in records)/len(records)
                          for m in ('HR@5', 'HR@10', 'NDCG@5', 'NDCG@10')}}
    out = folder / 'basic_train_final.json'
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'训练 Basic 已定稿：{len(records)} 条，保留全部训练会话。')
    print('完整有效 Top-10：', sum(r['valid_slots'] == 10 for r in records))
    print('正常返回但含无效推荐的位置：', sum(10-r['valid_slots'] for r in records))
    print('未解决的生成失败：0；新增 API 请求：0；未开始 PPO 训练。')
    for metric, value in result['summary'].items():
        print(f'{metric}: {value:.4f}')
    print('正式训练应读取：', out)


if __name__ == '__main__':
    main()
