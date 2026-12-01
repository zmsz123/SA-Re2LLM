"""读取与均值版一致的 Movie 会话，并保留历史电影的顺序。"""

import hashlib
import json
from pathlib import Path
import sys

import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "course_impl"))

from re2llm_agent import encode_items
from re2llm_data import load_assets

DATA_DIR = ROOT / "artifacts" / "original_re2llm"
METRICS = ("HR@5", "HR@10", "NDCG@5", "NDCG@10")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_movie_samples(split_names):
    split = read_json(DATA_DIR / "split.json")
    titles, hints, data, _ = load_assets()
    samples = {}
    for name in split_names:
        source = "test" if name == "test" else "train"
        lookup = {}
        for sample in data[source]:
            lookup[sample.id] = sample
        samples[name] = [lookup[ident] for ident in split[name]]
    return titles, hints, samples, split


def build_histories(titles, samples):
    # 只取观看历史。候选和真实下一部电影留给推荐与评分。
    vectors = encode_items(titles, samples)
    sequences = []
    lengths = []
    for sample in samples:
        sequence = torch.stack([vectors[movie_id] for movie_id in sample.history])
        sequences.append(sequence)
        lengths.append(len(sequence))
    return pad_sequence(sequences, batch_first=True), torch.tensor(lengths)


def summarize(records):
    summary = {}
    for metric in METRICS:
        summary[metric] = sum(record[metric] for record in records) / len(records)
    return summary
