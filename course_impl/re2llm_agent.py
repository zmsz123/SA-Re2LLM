"""Frozen BERT item encoder only; no alternative Agent or SA training code."""
import hashlib
import os

from re2llm_data import BERT, ROOT, RUN, metadata

os.environ['HF_HOME'] = str(ROOT / '.cache' / 'huggingface')
import torch


def encode_items(titles, samples):
    ids = {i for s in samples for i in s.history}
    texts = metadata(titles, ids)
    path = RUN / 'bert_items_v1.pt'
    RUN.mkdir(parents=True, exist_ok=True)
    cache = torch.load(path, map_location='cpu', weights_only=True) if path.exists() else {}
    keys = {i: hashlib.sha256((BERT + ':masked-token-mean-v1:' + t).encode()).hexdigest() for i,t in texts.items()}
    missing = sorted(i for i in ids if keys[i] not in cache)
    if missing:
        from transformers import BertModel, BertTokenizer
        model = BertModel.from_pretrained(BERT, local_files_only=True).eval()
        tok = BertTokenizer.from_pretrained(BERT, local_files_only=True)
        print(f'Encoding {len(missing)} uncached items', flush=True)
        with torch.inference_mode():
            for start in range(0, len(missing), 24):
                batch = missing[start:start+24]
                inputs = tok([texts[i] for i in batch], padding=True, truncation=True, return_tensors='pt')
                hidden = model(**inputs).last_hidden_state
                mask = inputs['attention_mask'].unsqueeze(-1)
                pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
                cache.update({keys[i]: v.clone() for i, v in zip(batch, pooled)})
                if start % 96 == 0:
                    print(f'BERT {min(start+len(batch),len(missing))}/{len(missing)}', flush=True)
        temp = path.with_suffix('.tmp')
        torch.save(cache, temp)
        temp.replace(path)
    return {i: cache[k] for i, k in keys.items()}

