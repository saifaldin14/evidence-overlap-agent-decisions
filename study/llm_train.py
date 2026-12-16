"""MLX LoRA policy-gradient fine-tuning of a small open model on the matched tool interfaces.

Usage: .mlx/bin/python llm_train.py <completion|resolution|base> <seed> <new-output-directory>
The agent chooses tool calls; the sound three-valued rule then completes, declines or escalates.
"""

import hashlib
import json
import random
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load
from mlx_lm.tuner.utils import linear_to_lora_layers

import agent_tasks as A
from environments import ENVIRONMENTS, SPEC, build

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT.parent / ".local-models/mlx/Qwen3-0.6B-4bit"
PIN = "436f0e55339b9374671332d6df47bbdb72f6d2e657c0d2a0a2a14657541b9f49"


class Agent:
    def __init__(self, seed: int, train: bool, cfg: dict):
        with (WEIGHTS / "model.safetensors").open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != PIN:
                raise ValueError("Quantized weights differ from the recorded conversion")
        mx.random.seed(seed)
        self.cfg = cfg
        self.model, self.tok = load(str(WEIGHTS))
        self.model.freeze()
        if train:
            linear_to_lora_layers(
                self.model,
                cfg["lora_layers"],
                {
                    "rank": cfg["lora_rank"],
                    "scale": cfg["lora_scale"],
                    "dropout": 0.0,
                    "keys": [
                        "self_attn.q_proj",
                        "self_attn.k_proj",
                        "self_attn.v_proj",
                        "self_attn.o_proj",
                    ],
                },
            )
        self.letters = {}
        for ch in A.LETTERS:
            ids = self.tok.encode(ch)
            if len(ids) != 1:
                raise ValueError("Option letter is not one token")
            self.letters[ch] = ids[0]

    def encode(self, content: str) -> list[int]:
        text = self.tok.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        return self.tok.encode(text)

    def logprobs(self, model, encoded, allowed):
        width = max(map(len, encoded))
        arr = mx.array([x + [0] * (width - len(x)) for x in encoded])
        last = mx.array([len(x) - 1 for x in encoded])
        hidden = model.model(arr)[mx.arange(len(encoded)), last]
        logits = model.model.embed_tokens.as_linear(hidden).astype(mx.float32)
        out = []
        for row, options in zip(logits, allowed):
            z = row[mx.array([self.letters[c] for c in options])] / self.cfg["temperature"]
            out.append(z - mx.logsumexp(z))
        return out


def orders(env, rng=None):
    """All (tool, plan) letter orders, or one drawn with rng."""
    from itertools import permutations

    tools = list(permutations(range(len(env.menu.queries))))
    plans = list(permutations(range(len(env.actions(frozenset(), 0))))) if not env.adaptive else [None]
    pairs = [(t, p) for t in tools for p in plans]
    return pairs if rng is None else rng.choice(pairs)


def averaged(agent, keys):
    """Option probabilities averaged over every letter and listing order."""
    table = {}
    for env, st in keys:
        options = env.actions(st[0], st[1])
        total = [0.0] * len(options)
        pairs = orders(env)
        for t, p in pairs:
            lp = agent.logprobs(
                agent.model,
                [agent.encode(A.prompt(env, *st, options, t, p))],
                [A.labels(env, options, t, p)],
            )[0]
            total = [a + float(b) / len(pairs) for a, b in zip(total, mx.exp(lp))]
        table[(env.name, *st)] = total
    return table


def train(kind: str, seed: int, folder: Path, envs=None, steps=None, lr=None, shuffle=False):
    cfg = SPEC["llm"]
    steps = cfg["steps"] if steps is None else steps
    lr = cfg["learning_rate"] if lr is None else lr
    rng = random.Random(seed)
    agent = Agent(seed, kind != "base", cfg)
    envs = [build(name) for name in ENVIRONMENTS] if envs is None else envs
    keys = [(env, st) for env in envs for st in A.states(env)]
    encoded = [agent.encode(A.prompt(env, *st, env.actions(st[0], st[1]))) for env, st in keys]
    allowed = [A.labels(env, env.actions(st[0], st[1])) for env, st in keys]
    log = {
        "kind": kind,
        "seed": seed,
        "states": len(keys),
        "mlx": mx.__version__,
        "learning_rate": lr,
        "curve": [],
    }
    log["shuffled"] = shuffle
    opt = optim.Adam(learning_rate=lr)
    order = list(range(len(keys)))
    micro = cfg["micro_batch"]
    chunks = [order[i : i + micro] for i in range(0, len(order), micro)]
    for step in range(steps + 1):
        start = time.time()
        if shuffle and step < steps and kind != "base":
            drawn = [orders(env, rng) for env, _ in keys]
            options = [env.actions(st[0], st[1]) for env, st in keys]
            encoded = [
                agent.encode(A.prompt(env, *st, o, *d)) for (env, st), o, d in zip(keys, options, drawn)
            ]
            allowed = [A.labels(env, o, *d) for (env, _), o, d in zip(keys, options, drawn)]
        elif shuffle:
            table = averaged(agent, keys)
            log["final_stochastic"] = {env.name: A.expected(env, table) for env in envs}
            break
        table = {}
        for chunk in chunks:
            lps = agent.logprobs(agent.model, [encoded[i] for i in chunk], [allowed[i] for i in chunk])
            mx.eval(lps)
            for i, lp in zip(chunk, lps):
                env, st = keys[i]
                table[(env.name, *st)] = [float(x) for x in mx.exp(lp)]
        exact = {env.name: A.expected(env, table) for env in envs}
        if step == steps or kind == "base":
            log["final_stochastic"] = exact
            break
        weights, sampled = {}, {}
        for env in envs:
            outcomes = []
            for _ in range(cfg["episodes_per_environment"]):
                world = sum(1 << i for i, p in enumerate(env.prior) if rng.random() < float(p))
                used, seen, yes, visits = frozenset(), 0, 0, []
                while env.decision(seen, yes) == "D":
                    options = env.actions(used, seen)
                    if not options:
                        break
                    k = rng.choices(range(len(options)), weights=table[(env.name, used, seen, yes)])[0]
                    visits.append(((used, seen, yes), k))
                    chosen, mask = env.reveal(options[k])
                    used, seen = used | chosen, seen | mask
                    yes = world & seen
                outcomes.append((A.reward(kind, env.decision(seen, yes)), visits))
            mean = sum(r for r, _ in outcomes) / len(outcomes)
            sampled[env.name] = round(mean, 4)
            for r, visits in outcomes:
                for st, k in visits:
                    weights[(env.name, *st, k)] = weights.get((env.name, *st, k), 0.0) + r - mean
        total = cfg["episodes_per_environment"] * len(envs)
        acc = None
        for chunk in chunks:
            coef = [
                [
                    weights.get((keys[i][0].name, *keys[i][1], k), 0.0) / total
                    for k in range(len(allowed[i]))
                ]
                for i in chunk
            ]
            if not any(any(c) for c in coef):
                continue

            def loss_fn(model, chunk=chunk, coef=coef):
                lps = agent.logprobs(model, [encoded[i] for i in chunk], [allowed[i] for i in chunk])
                return -sum((lp * mx.array(c)).sum() for lp, c in zip(lps, coef))

            _, grads = nn.value_and_grad(agent.model, loss_fn)(agent.model)
            mx.eval(grads)
            acc = grads if acc is None else tree_map(lambda a, b: a + b, acc, grads)
        if acc is not None:
            opt.update(agent.model, acc)
            mx.eval(agent.model.parameters(), opt.state)
        mx.clear_cache()
        log["curve"].append(
            {
                "step": step,
                "sampled_reward": sampled,
                "exact": exact,
                "seconds": round(time.time() - start, 2),
            }
        )
        print(
            kind, seed, step, {k: v for k, v in exact.items()}, round(time.time() - start, 1), flush=True
        )
    log["evaluation"] = {}
    for env in envs:
        p, r = env.evaluate(A.policy_from(table))
        log["evaluation"][env.name] = {
            "completion": str(p),
            "refusal": str(r),
            "policy": [
                {"used": sorted(st[0]), "seen": st[1], "yes": st[2], "probs": table[(env.name, *st)]}
                for e, st in keys
                if e is env
            ],
        }
    log["predicted"] = {env.name: [str(x) for x in env.predicted()] for env in envs}
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
        name = f"llm-{kind}-{seed}" + ("-shuffled" if shuffle else "")
        with (folder / f"{name}.json").open("x") as f:
            json.dump(log, f, indent=1, sort_keys=True)
        adapters = dict(tree_flatten(agent.model.trainable_parameters()))
        if adapters:
            (ROOT / ".adapters").mkdir(exist_ok=True)
            mx.savez(str(ROOT / ".adapters" / f"{name}.npz"), **adapters)
    print(kind, seed, {k: v["completion"] for k, v in log["evaluation"].items()}, flush=True)
    return log


if __name__ == "__main__":
    train(sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), shuffle=sys.argv[4:] == ["shuffle"])
