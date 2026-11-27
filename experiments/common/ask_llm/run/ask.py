from pathlib import Path
import os
os.chdir(Path(__file__).resolve().parent)
# -*- coding: utf-8 -*-
import importlib.util
import math
import os
import sys
import time

import numpy as np
from tqdm import tqdm

MODELS_DIR = "../models"
FEATURE_DIR = "../features/"
RES_ROOT = "../res"

PROMPT_TEMPLATE = (
    "Determine whether there is a synergistic effect or causal relationship "
    "between {a} and {b}.\n\n"
    "Return exactly one word:\n"
    "Yes\n"
    "or\n"
    "No\n\n"
    "Answer:"
)


def read_names(path):
    with open(path, "r") as f:
        return [line.strip() for line in f if line.strip()]


def load_config(name: str):
    path = os.path.join(MODELS_DIR, f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def ask(client, model, a, b):
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "user",
                        "content": PROMPT_TEMPLATE.format(a=a, b=b)
                    }
                ],
                max_tokens=1,
                temperature=0,
                logprobs=True,
                top_logprobs=10,
                extra_body={
                    "chat_template_kwargs": {
                        "enable_thinking": False,
                        "thinking_mode": "disable"
                    }
                }
            )
            choice = resp.choices[0]
            token_info = choice.logprobs.content[0]

            yes_prob = 0.0
            no_prob = 0.0

            for item in token_info.top_logprobs:
                token = item.token
                prob = math.exp(item.logprob)
                if token == "Yes":
                    yes_prob = prob
                elif token == "No":
                    no_prob = prob

            total = yes_prob + no_prob
            if total > 0:
                yes_prob /= total
                no_prob /= total

            return {
                "yes_prob": yes_prob,
                "raw_token": token_info.token
            }

        except Exception as e:
            if attempt == 2:
                raise e
            time.sleep(2 ** attempt)


def main(model_name, skip_rna_rna=True):
    cfg = load_config(model_name)

    client_kwargs = {"api_key": cfg.API_KEY}
    if getattr(cfg, "BASE_URL", None):
        client_kwargs["base_url"] = cfg.BASE_URL

    from openai import OpenAI
    client = OpenAI(**client_kwargs)

    res_dir = os.path.join(RES_ROOT, model_name)
    prob_file = os.path.join(res_dir, "prob.npy")
    names_file = os.path.join(res_dir, "names.txt")

    os.makedirs(res_dir, exist_ok=True)

    rna = read_names(os.path.join(FEATURE_DIR, "rna.txt"))
    protein = read_names(os.path.join(FEATURE_DIR, "protein.txt"))
    rna_set = set(rna)
    combined = rna + protein
    N = len(combined)

    if os.path.exists(names_file):
        old_names = read_names(names_file)
        old_N = len(old_names)
    else:
        old_names = []
        old_N = 0

    new_set = set(combined)
    added = [name for name in old_names if name not in new_set]
    union = old_names + [name for name in combined if name not in set(old_names)]

    if old_N and added:
        print(f"Old features absent from current list (kept as-is): "
              f"{len(added)} (e.g. {added[:5]}...)")
    if len(union) != old_N:
        print(f"Union N={len(union)} (was {old_N}, added "
              f"{len(union) - old_N} new from current features)")

    if old_N:
        old_prob = np.load(prob_file)
        old_expected = old_N * (old_N - 1) // 2
        if old_prob.ndim != 1 or old_prob.shape[0] != old_expected:
            raise ValueError(
                f"Existing prob.npy shape {old_prob.shape} != ({old_expected},) "
                "upper-tri flat; cannot attach"
            )
        old_i, old_j = np.triu_indices(old_N, 1)
        temp = np.full((old_N, old_N), -1.0, dtype=np.float32)
        temp[old_i, old_j] = old_prob
        temp[old_j, old_i] = old_prob
        mat = np.full((len(union), len(union)), -1.0, dtype=np.float32)
        old_pos = list(range(old_N))
        mat[np.ix_(old_pos, old_pos)] = temp
    else:
        mat = np.full((len(union), len(union)), -1.0, dtype=np.float32)

    combined = union
    N = len(combined)

    print("Re-sorting union alphabetically...")
    sorted_order = np.argsort(combined)
    combined_sorted = [combined[i] for i in sorted_order]
    mat = mat[np.ix_(sorted_order, sorted_order)]

    upper = np.triu_indices(N, 1)
    prob = mat[upper[0], upper[1]]

    is_rna = np.array([name in rna_set for name in combined_sorted], dtype=bool)
    is_candidate = np.array([name in new_set for name in combined_sorted],
                            dtype=bool)
    askable = is_candidate[upper[0]] & is_candidate[upper[1]]
    if skip_rna_rna:
        askable &= ~(is_rna[upper[0]] & is_rna[upper[1]])

    np.save(prob_file, prob)
    with open(names_file, "w") as f:
        f.write("\n".join(combined_sorted))
    combined = combined_sorted

    total_pairs = int(askable.sum())
    done_pairs = int((~np.isclose(prob, -1.0) & askable).sum())
    pending = total_pairs - done_pairs
    skipped = N * (N - 1) // 2 - total_pairs
    print(f"N={N}, total upper-tri pairs={N*(N-1)//2}, askable={total_pairs}, "
          f"pending={pending}, done={done_pairs}, "
          f"off-scope(external/old-rna-rna)={skipped}")

    ai = upper[0]
    aj = upper[1]

    with tqdm(total=total_pairs, desc=model_name) as pbar:
        pbar.update(done_pairs)

        for k, (i, j) in enumerate(zip(ai, aj)):
            if not askable[k]:
                continue
            if not np.isclose(prob[k], -1.0):
                continue

            if np.random.random() < 0.5:
                a, b = combined[j], combined[i]
            else:
                a, b = combined[i], combined[j]

            res = ask(
                client,
                cfg.MODEL,
                a,
                b,
            )

            prob[k] = res["yes_prob"]
            pbar.update(1)
            pbar.set_postfix({
                f"{combined[i]}|{combined[j]}": f"{prob[k]:.3f}"
            })

            if pbar.n % 10000 == 0:
                np.save(prob_file, prob)

    np.save(prob_file, prob)
    print(f"Done. Matrix (alpha-sorted) saved in {res_dir}")


if __name__ == "__main__":
    args = sys.argv[1:]
    model = args[0] if args else None
    skip_rna_rna = "--ask-rna-rna" not in args
    if not model:
        print("usage: python ask_pairs_resume.py <model_name> [--ask-rna-rna]")
        sys.exit(1)
    main(model, skip_rna_rna=skip_rna_rna)
