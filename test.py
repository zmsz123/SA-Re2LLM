import argparse
import json
import os
import pickle
import random
import warnings

import pandas as pd
import torch
import torch.nn as nn
from transformers import BertModel, BertTokenizer, logging

from eval_metrics import evaluate_output_file
from llm_client import DEEPSEEK_BASE_URL, DEEPSEEK_MODEL, get_completion

warnings.filterwarnings("ignore", category=UserWarning)
logging.set_verbosity_error()

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Actor(nn.Module):
    def __init__(self, device=DEVICE):
        super(Actor, self).__init__()
        self.device = device
        self.fc1 = nn.Linear(768, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, 21)
        self.activate_func = nn.Tanh()
        self.to(self.device)

    def forward(self, s):
        s = s.to(self.device)
        s = self.activate_func(self.fc1(s))
        s = self.activate_func(self.fc2(s))
        a_prob = torch.softmax(self.fc3(s), dim=1)
        return a_prob


def main(args):
    device = torch.device(args.device) if args.device else DEVICE
    print(f"Using device: {device}")

    dataset_dir = os.path.join(".", args.dataset)
    with open(os.path.join(dataset_dir, "example_test.txt"), "rb") as file:
        data = pickle.load(file)
    with open(os.path.join(dataset_dir, "example_test_text.json"), "r", encoding="utf-8") as file:
        txtdata = json.load(file)
    with open(os.path.join(dataset_dir, "hints.json"), "r", encoding="utf-8") as file:
        hint_set = json.load(file)

    tokenizer = BertTokenizer.from_pretrained("JiaqiLee/imdb-finetuned-bert-base-uncased")
    model = BertModel.from_pretrained("JiaqiLee/imdb-finetuned-bert-base-uncased")
    model.to(device)
    model.eval()

    if args.dataset == "movie":
        movie_df = pd.read_csv(os.path.join(dataset_dir, "movies.dat"), delimiter="\t", encoding="ISO-8859-1")
        director_df = pd.read_csv(os.path.join(dataset_dir, "movie_directors.dat"), delimiter="\t", encoding="ISO-8859-1")
        country_df = pd.read_csv(os.path.join(dataset_dir, "movie_countries.dat"), delimiter="\t", encoding="ISO-8859-1")
        actor_df = pd.read_csv(os.path.join(dataset_dir, "movie_actors.dat"), delimiter="\t", encoding="ISO-8859-1")
        genre_df = pd.read_csv(os.path.join(dataset_dir, "movie_genres.dat"), delimiter="\t", encoding="ISO-8859-1")
    elif args.dataset == "game":
        with open(os.path.join(dataset_dir, "num_to_title.json"), "r", encoding="utf-8") as file:
            n2t = json.load(file)
        with open(os.path.join(dataset_dir, "title_to_attr.json"), "r", encoding="utf-8") as file:
            t2a = json.load(file)
    else:
        raise ValueError(f"Unknown domain: {args.dataset}")

    def get_embedding_for_games(i):
        def get_game_text(num):
            title = n2t.get(str(num))
            attrs = t2a.get(title) if title is not None else None
            if not attrs:
                return "Category: Unknown. Main category: Unknown. Brand: Unknown. Feature: Unknown. Description: Unknown."
            cats = "; ".join(attrs.get("category") or ["Unknown"])
            main_cat = (attrs.get("main_cat") or ["Unknown"])[0]
            brand = (attrs.get("brand") or ["Unknown"])[0]
            features = attrs.get("feature") or []
            fe = features[random.randint(0, len(features) - 1)] if features else "Unknown"
            descriptions = attrs.get("description") or []
            de = descriptions[random.randint(0, len(descriptions) - 1)] if descriptions else "Unknown"
            text = (
                f"Category: {cats}. Main category: {main_cat}. Brand: {brand}. "
                f"Feature: {fe}. Description: {de}."
            )
            return text[:512]

        def generate_txt_embeddings(input_text):
            inputs = tokenizer(input_text, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
            return outputs.last_hidden_state.mean(dim=1)  # (1, 768)

        embs = []
        for each in data[i][0]:
            embs.append(generate_txt_embeddings(get_game_text(str(each))))
        return torch.mean(torch.stack(embs), dim=0)

    def get_embedding_for_movies(i):
        def get_genre_sequence(idx, data_):
            all_genre = []
            for each in data_[idx][0]:
                genre_ = genre_df.loc[genre_df["movieID"] == each, "genre"].values
                all_genre.append(list(genre_))
            return all_genre

        def get_year_sequence(idx, data_):
            all_year = []
            for each in data_[idx][0]:
                vals = movie_df.loc[movie_df["id"] == each, "year"].values
                all_year.append(vals[0] if len(vals) > 0 else "Unknown")
            return all_year

        def get_director_sequence(idx, data_):
            director_list = []
            for each in data_[idx][0]:
                vals = director_df.loc[director_df["movieID"] == each, "directorName"].values
                director_list.append(vals[0] if len(vals) > 0 else "Unknown")
            return director_list

        def get_country_sequence(idx, data_):
            country_list = []
            for each in data_[idx][0]:
                vals = country_df.loc[country_df["movieID"] == each, "country"].values
                country_list.append(vals[0] if len(vals) > 0 else "Unknown")
            return country_list

        def get_actors_by_ranking(movie_id, dataframe):
            movie_actors = dataframe[dataframe["movieID"] == movie_id]
            sorted_actors = movie_actors.sort_values(by="ranking")
            actor_names_sorted = sorted_actors["actorName"].tolist()
            return actor_names_sorted[:4]

        def get_actor_sequence(idx, data_):
            actors_lists = []
            for each in data_[idx][0]:
                actors_list = get_actors_by_ranking(each, actor_df)
                actors_lists.append(actors_list)
            return actors_lists

        def get_title_sequence(idx, data_):
            all_title = []
            for each in data_[idx][0]:
                title_ = movie_df.loc[movie_df["id"] == each, "title"].values
                all_title.append(list(title_))
            return all_title

        genres_list = get_genre_sequence(i, data)
        production_years_list = get_year_sequence(i, data)
        director_names_list = get_director_sequence(i, data)
        actor_names_list = get_actor_sequence(i, data)
        country_list = get_country_sequence(i, data)
        title_list = get_title_sequence(i, data)

        def prepare_input(genres, director, actors, country, year, title):
            genres_str = ", ".join(genres)
            actors_str = ", ".join(actors)
            return (
                f"Genres: {genres_str}; Director: {director}; Actors: {actors_str}; "
                f"Country: {country}; Year: {year}; Title: {title}"
            )

        def generate_embeddings(input_text):
            inputs = tokenizer(input_text, return_tensors="pt", padding=True, truncation=True)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
            return outputs.last_hidden_state.mean(dim=1)

        all_movie_embeddings = []
        for genres, production_years, director_names, actors, country, title in zip(
            genres_list,
            production_years_list,
            director_names_list,
            actor_names_list,
            country_list,
            title_list,
        ):
            input_text = prepare_input(genres, director_names, actors, country, production_years, title)
            embedding = generate_embeddings(input_text)
            all_movie_embeddings.append(embedding)
        return torch.mean(torch.stack(all_movie_embeddings), dim=0)

    model_a = Actor(device=device)
    model_path = args.testdir if args.testdir.endswith(".pth") else args.testdir + ".pth"
    state_dict = torch.load(model_path, map_location=device)
    model_a.load_state_dict(state_dict)
    model_a.eval()

    num_samples = min(len(data), len(txtdata))
    if args.max_samples is not None:
        num_samples = min(num_samples, args.max_samples)

    output_path = args.output if args.output.endswith(".txt") else args.output + ".txt"
    print(f"Dataset: {args.dataset} | Samples to run: {num_samples} | LLM: {args.llm_model}")

    for i in range(num_samples):
        prompt = txtdata[i]["prompt"]
        if args.dataset == "movie":
            state = get_embedding_for_movies(i)
        else:
            state = get_embedding_for_games(i)

        with torch.no_grad():
            logits = model_a(state)
            _, max_index = torch.max(logits, dim=1)
        hint_idx = max_index.item()
        hint = hint_set[hint_idx]
        if hint:
            prompt = prompt + " Hint: " + hint
        label = txtdata[i]["label"]

        if args.dry_run:
            print(f"[DRY RUN] Sample {i}: selected hint_idx={hint_idx}, hint={hint!r}, label={label!r}")
            continue

        response = get_completion(
            prompt=prompt,
            model=args.llm_model,
            temperature=0,
            api_key=args.api_key,
            base_url=args.base_url,
        )
        with open(output_path, "a", encoding="utf-8") as file:
            file.write(f"Label:{label}\nOutput: {response}\n\n\n\n")
        print(f"[{i + 1}/{num_samples}] Done (hint_idx={hint_idx})")

    if not args.dry_run and os.path.exists(output_path):
        evaluate_output_file(output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Hyperparameter Setting for Re2LLM")
    parser.add_argument("--testdir", type=str, default="test_model", help="name-saved-model")
    parser.add_argument("--output", type=str, default="output", help="save LLM outputs")
    parser.add_argument("--dataset", type=str, default="movie", help="movie or game")
    parser.add_argument("--llm_model", type=str, default=DEEPSEEK_MODEL, help="DeepSeek model name (e.g., deepseek-chat)")
    parser.add_argument("--api_key", type=str, default=None, help="DeepSeek API key (overrides llm_client.py / env)")
    parser.add_argument("--base_url", type=str, default=DEEPSEEK_BASE_URL, help="DeepSeek API base URL")
    parser.add_argument("--device", type=str, default=None, help="Device override: cpu or cuda (auto-detected by default)")
    parser.add_argument("--max_samples", type=int, default=None, help="Optional limit on number of test samples")
    parser.add_argument("--dry_run", action="store_true", help="Run BERT + PPO Actor locally without calling DeepSeek API")
    args = parser.parse_args()

    main(args)
