"""Freeze a reproducible data split for original Re2LLM; no API or training."""
import hashlib
import json
import random
from pathlib import Path

from re2llm_data import ROOT, load_assets


def main():
    _, hints, data, audit = load_assets()
    # Split by complete history, so repeated histories cannot cross train/validation.
    groups = {}
    for sample in data['train']:
        groups.setdefault(sample.history, []).append(sample.id)
    histories = list(groups)
    random.Random(2026).shuffle(histories)
    train, validation = [], []
    for history in histories:
        destination = validation if len(validation) < 96 else train
        destination.extend(groups[history])
    asset_digest = hashlib.sha256(json.dumps(
        [(s.id, s.history, s.candidates, s.label, s.prompt)
         for part in ('train', 'test') for s in data[part]] + hints,
        ensure_ascii=False).encode('utf-8')).hexdigest()
    manifest = {'seed': 2026, 'asset_digest': asset_digest, 'train': train,
                'validation': validation, 'test': [s.id for s in data['test']],
                'audit': audit, 'scope': 'Released Movie Hint library; original mean-state Agent; replacement recommendation LLM'}
    output = ROOT / 'artifacts' / 'original_re2llm' / 'split.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        if json.loads(output.read_text(encoding='utf-8')) != manifest:
            raise RuntimeError('Existing split differs; refusing to overwrite it.')
        status = '已核对已有划分'
    else:
        output.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
        status = '已保存划分'
    print(f'{status}：训练 {len(train)} 条，验证 {len(validation)} 条，测试 {len(manifest["test"])} 条')
    print('同一完整历史不会跨训练、验证、测试集合。')
    print('未调用 API，未加载官方权重，未开始训练。')
    print('文件：', output)


if __name__ == '__main__':
    main()
