"""Data and model response handling for the Movie experiment."""

import csv
import hashlib
import json
import math
import os
import pickle
import re
import sqlite3
import unicodedata
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MOVIE = ROOT / 'upstream' / 'movie'
RUN = ROOT / 'artifacts' / 'two_day_movie'
BERT = 'JiaqiLee/imdb-finetuned-bert-base-uncased'
MODEL = 'deepseek-flash'


def norm(text):
    text = text.translate(str.maketrans({'’': "'", '‘': "'", '“': '"', '”': '"'}))
    return ' '.join(unicodedata.normalize('NFKC', text).casefold().split())


def rows(name):
    with (MOVIE / f'{name}.dat').open(encoding='latin-1', newline='') as stream:
        yield from csv.DictReader(stream, delimiter='\t')


@dataclass(frozen=True)
class Sample:
    id: str
    history: tuple
    candidates: tuple
    label: str
    prompt: str


def load_assets():
    titles = {int(row['id']): row for row in rows('movies')}
    hints = json.loads((MOVIE / 'hints.json').read_text(encoding='utf-8'))
    if len(hints) != 21 or hints[0] or not all(hints[1:]):
        raise ValueError('Expected 20 hints and action 0 (no hint)')
    out, counts = {}, {}
    for split in ('train', 'test'):
        # Read only the trusted local author data; the .txt files contain pickles.
        raw = pickle.loads((MOVIE / f'example_{split}.txt').read_bytes())
        texts = json.loads((MOVIE / f'example_{split}_text.json').read_text(encoding='utf-8'))
        counts[split] = {'raw': len(raw), 'text': len(texts), 'rejected': []}
        out[split] = []
        for i, (history, target, candidates) in enumerate(raw[:len(texts)]):
            prompt, label = texts[i]['prompt'], texts[i]['label']
            before, separator, after = prompt.partition('candidate set: ')
            shown = before.split('movies in order: ', 1)[-1].split('. Based on these interactions', 1)[0]
            displayed = re.split(r'\.\s*Please recommend', after, maxsplit=1)[0]
            # Reconcile only encoding differences when the released text contains replacement characters.
            def compatible(actual, expected):
                a, b = norm(actual), norm(expected)
                return a == b or ('\ufffd' in a and re.sub('[^a-z0-9]', '', a) == re.sub('[^a-z0-9]', '', b))
            published = tuple(displayed.split('; '))
            expected = tuple(titles[j]['title'] for j in candidates)
            if (not separator or not compatible(shown, '; '.join(titles[j]['title'] for j in history))
                    or not compatible(label, titles[target]['title']) or len(published) != 50 or len(expected) != 50
                    or not all(compatible(a, b) for a, b in zip(published, expected))
                    or candidates.count(target) != 1 or sum(norm(c) == norm(label) for c in published) != 1):
                counts[split]['rejected'].append(i)
                continue
            out[split].append(Sample(f'{split}:{i}', tuple(history), published, label, prompt))
    overlap = {s.history for s in out['train']} & {s.history for s in out['test']}
    counts['excluded_test_history_overlap'] = [s.id for s in out['test'] if s.history in overlap]
    out['test'] = [s for s in out['test'] if s.history not in overlap]
    return titles, hints, out, counts


def metadata(titles, ids):
    indexes = defaultdict(lambda: defaultdict(list))
    for table, field in [('genres', 'genre'), ('directors', 'directorName'),
                         ('countries', 'country'), ('actors', 'actorName')]:
        for row in rows(f'movie_{table}'):
            i = int(row['movieID'])
            if i in ids:
                indexes[i][table].append((int(row['ranking']), row[field]) if table == 'actors' else row[field])
    result = {}
    for i in ids:
        x, t = indexes[i], titles[i]
        genres = ', '.join(x['genres'])
        director = next(iter(x['directors']), '')
        country = next(iter(x['countries']), '')
        actors = ', '.join(name for _, name in sorted(x['actors'], key=lambda item: item[0])[:4])
        result[i] = (f'Genres: {genres}; Director: {director}; Actors: {actors}; '
                     f'Country: {country}; Year: {t["year"]}; Title: {[t["title"]]}')
    return result


def prompt_for(sample, action, hints):
    hint = (' '.join(hints[1:]) if action == -1 else hints[action])
    return sample.prompt + ' Use numbered bullet points.' + (f' Hint: {hint}' if hint else '')


def score(text, sample):
    candidates = {norm(c): c for c in sample.candidates}
    numbered = {}
    for line in text.splitlines():
        m = re.match(r'^\s*(\d{1,2})[.)]\s+(.+?)\s*$', line)
        if m and 1 <= int(m[1]) <= 10:
            # A new numbered list replaces introductory numbered analysis.
            # Choose the final list without consulting the evaluation target.
            if int(m[1]) == 1 and numbered:
                numbered = {}
            body = m[2].strip()
            # Explicit source -> recommendation formatting, with the destination bolded.
            arrow = re.match(r'^\*{0,2}[^→]+→\s*\*{0,2}([^*]+)\*\*(?:\s|:|$)', body)
            if arrow:
                body = '**' + arrow[1].strip() + '**'
            bold_title = re.match(r'^\*\*(.+?)\*\*(?:\s|:|$)', body)
            title = norm(body)
            if title not in candidates:
                title = norm(bold_title[1] if bold_title else re.split(r'\s+(?:[–—]|-)\s+', body, maxsplit=1)[0])
            if title not in candidates:
                # Accept only appended parenthetical aliases, with a unique candidate.
                # Do not strip parentheses from actual candidate names or use the label.
                matches = [c for c in candidates if title.startswith(c + ' (')
                           and re.fullmatch(r'(?:\s+\([^()]+\))+', title[len(c):])]
                if len(matches) == 1:
                    title = matches[0]
            numbered.setdefault(int(m[1]), title)
    slots, seen = [None] * 10, set()
    for rank, title in sorted(numbered.items()):
        if title in candidates and title not in seen:
            slots[rank - 1] = candidates[title]
            seen.add(title)
    rank = next((i for i, title in enumerate(slots, 1) if title and norm(title) == norm(sample.label)), None)
    return {'parser': 'numbered-explicit-title-v4', 'rank': rank, 'titles': slots, 'valid_slots': len(seen),
            'invalid_positions': [{'position': i, 'extracted': numbered.get(i),
                                   'reason': 'missing' if i not in numbered else
                                   ('duplicate' if numbered[i] in candidates else 'unmatched')}
                                  for i, title in enumerate(slots, 1) if title is None],
            **{f'HR@{k}': int(rank is not None and rank <= k) for k in (5, 10)},
            **{f'NDCG@{k}': 1 / math.log2(rank + 1) if rank is not None and rank <= k else 0.
               for k in (5, 10)}}


class Responses:
    def __init__(self, hints, limit=0, workers=8, max_tokens=512):
        RUN.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(RUN / 'responses.sqlite3')
        self.db.execute('CREATE TABLE IF NOT EXISTS completions (id TEXT PRIMARY KEY, data TEXT NOT NULL)')
        self.hints, self.limit, self.calls, self.workers = hints, limit, 0, workers
        self.max_tokens = max_tokens
        self.client = None

    def _request(self, prompt):
        response = self.client.chat.completions.create(
            model=MODEL, messages=[{'role': 'user', 'content': prompt}], temperature=0,
            max_tokens=self.max_tokens, extra_body={'thinking': {'type': 'disabled'}})
        choice = response.choices[0]
        if not choice.message.content:
            raise RuntimeError('Empty recommendation; no score recorded')
        return {'text': choice.message.content, 'model': response.model,
                'finish': choice.finish_reason, 'usage': response.usage.model_dump() if response.usage else None}

    def get(self, pairs):
        prompts = [prompt_for(s, a, self.hints) for s, a in pairs]
        ids = [hashlib.sha256(f'deepseek-nonthinking-{self.max_tokens}-t0-user-v1:{MODEL}:{p}'.encode()).hexdigest() for p in prompts]
        available, missing = {}, {}
        for ident, prompt in zip(ids, prompts):
            cached = self.db.execute('SELECT data FROM completions WHERE id=?', (ident,)).fetchone()
            if cached:
                available[ident] = json.loads(cached[0])
            else:
                missing[ident] = prompt
        if self.calls + len(missing) > self.limit:
            raise RuntimeError(f'API cap: need {len(missing)} new requests; {self.limit-self.calls} remain')
        if missing and self.client is None:
            from openai import OpenAI
            envfile = ROOT / '.env'
            lines = envfile.read_text(encoding='utf-8-sig').splitlines() if envfile.exists() else []
            dotenv = {k.strip(): v.strip().strip('"\'') for line in lines
                      if not line.lstrip().startswith('#') and '=' in line for k, v in [line.split('=', 1)]}
            secret = os.getenv('DEEPSEEK_API_KEY') or dotenv.get('DEEPSEEK_API_KEY')
            if not secret:
                raise RuntimeError('Set DEEPSEEK_API_KEY in local .env (do not paste it into chat)')
            self.client = OpenAI(api_key=secret, base_url='https://api.deepseek.com', timeout=40, max_retries=0)
        errors = []
        if missing:
            with ThreadPoolExecutor(max_workers=self.workers) as pool:
                tasks = {ident: pool.submit(self._request, prompt) for ident, prompt in missing.items()}
                self.calls += len(tasks)
                for ident, task in tasks.items():
                    try:
                        completion = task.result()
                    except Exception as e:
                        errors.append(f'{type(e).__name__} (HTTP {getattr(e, "status_code", None)})')
                        continue
                    self.db.execute('INSERT OR IGNORE INTO completions VALUES (?,?)', (ident, json.dumps(completion)))
                    self.db.commit()
                    available[ident] = completion
            if errors:
                raise RuntimeError(f'{len(errors)} API request(s) failed: {errors[0]}; successful responses cached')
        return [dict(available[ident], **score(available[ident]['text'], s)) for (s, _), ident in zip(pairs, ids)]

