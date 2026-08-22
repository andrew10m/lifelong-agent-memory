import argparse
import random
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
import warnings

warnings.filterwarnings("ignore")

CLASSES = [0, 1, 2, 3]
KEYWORDS = {
    0: ["server", "reboot"],
    1: ["ticket", "escalate"],
    2: ["log", "monitor"],
    3: ["notify", "broadcast"],
}
NOISE_WORDS = ["today", "please", "system", "update", "report", "quick",
               "status", "review", "request", "issue", "customer", "queue"]
FLIP_MAP = {0: 1, 1: 0, 2: 3, 3: 2}
MODIFIERS = ["NOT", "CRITICAL"]

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def generate_episode(mode, n_steps, p_modifier=0.5, seed=0):
    rng = random.Random(seed)
    episode = []
    for _ in range(n_steps):
        topic_cls = rng.choice(CLASSES)
        anchor, secondary = KEYWORDS[topic_cls]
        kw = [anchor] + ([secondary] if rng.random() < 0.5 else [])
        noise = rng.sample(NOISE_WORDS, k=1)
        tokens = kw + noise
        
        modifier = None
        label = topic_cls
        if mode == "B" and rng.random() < p_modifier:
            modifier = rng.choice(MODIFIERS)
            label = FLIP_MAP[topic_cls]
            
        if modifier:
            tokens.insert(rng.randint(0, len(tokens)), modifier)
            
        rng.shuffle(tokens)
        episode.append((" ".join(tokens), label))
    return episode

class AttentionMemoryAgent(torch.nn.Module):
    def __init__(self, k_mem, memory_type, decay=0.95):
        super().__init__()
        self.k = k_mem
        self.type = memory_type
        self.decay = decay
        self.memory = []

    def predict(self, query_emb):
        if not self.memory:
            return None, None

        keys = torch.stack([m['emb'] for m in self.memory])
        labels = torch.tensor([m['label'] for m in self.memory])
        
        sims = F.cosine_similarity(query_emb.unsqueeze(0), keys)
        
        if self.type == "decision":
            errors = torch.tensor([m['error'] for m in self.memory], dtype=torch.float32)
            scores = sims * (1.0 + errors)
        else:
            scores = sims

        top_k = min(self.k, len(self.memory))
        top_scores, top_idx = torch.topk(scores, top_k)
        
        weights = F.softmax(top_scores / 0.1, dim=0)
        
        votes = torch.zeros(len(CLASSES))
        for w, idx in zip(weights, top_idx):
            votes[labels[idx]] += w.item()
            
        pred = torch.argmax(votes).item()
        return pred, votes

    def update(self, emb, label, error):
        if self.type == "decision":
            for m in self.memory:
                m['error'] *= self.decay

        if len(self.memory) < self.k:
            self.memory.append({'emb': emb, 'label': label, 'error': error})
        else:
            if self.type == "decision":
                min_idx = min(range(len(self.memory)), key=lambda i: self.memory[i]['error'])
                if error >= self.memory[min_idx]['error']:
                    self.memory[min_idx] = {'emb': emb, 'label': label, 'error': error}
            else:
                same_label_idx = [i for i, m in enumerate(self.memory) if m['label'] == label]
                evict_idx = same_label_idx[0] if same_label_idx else 0
                self.memory.pop(evict_idx)
                self.memory.append({'emb': emb, 'label': label, 'error': error})

def run_episode(episode, embeddings, memory_agent):
    flags = []
    for (text, label), emb in zip(episode, embeddings):
        pred, votes = memory_agent.predict(emb)
        
        if pred is None:
            pred = random.choice(CLASSES)
            proba_true = 1.0 / len(CLASSES)
        else:
            proba_true = votes[label].item()

        flags.append(int(pred == label))
        memory_agent.update(emb, label, 1.0 - proba_true)
        
    return flags

def moving_average(a, n):
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1:] / n

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_steps", type=int, default=150)
    parser.add_argument("--n_runs", type=int, default=10)
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--k_mem", type=int, default=5)
    parser.add_argument("--model", type=str, default="all-MiniLM-L6-v2")
    args = parser.parse_args()

    embedder = SentenceTransformer(args.model)
    results = {mode: {mem: [] for mem in ["Semantic", "Decision"]} for mode in ["A", "B"]}

    for mode in ["A", "B"]:
        for run in range(args.n_runs):
            set_seed(run)
            episode = generate_episode(mode, args.n_steps, seed=run)
            texts = [t for t, _ in episode]
            embeddings = torch.tensor(embedder.encode(texts, show_progress_bar=False))
            
            for mem_type in ["Semantic", "Decision"]:
                set_seed(run)
                agent = AttentionMemoryAgent(args.k_mem, mem_type.lower())
                flags = run_episode(episode, embeddings, agent)
                ma = moving_average(flags, n=args.window)
                ma_padded = np.concatenate([np.full(args.window - 1, np.nan), ma])
                results[mode][mem_type].append(ma_padded)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
    colors = {"Semantic": "tab:orange", "Decision": "tab:blue"}

    for ax, mode in zip(axes, ["A", "B"]):
        for mem_type in ["Semantic", "Decision"]:
            data = np.array(results[mode][mem_type])
            mean = np.nanmean(data, axis=0)
            std = np.nanstd(data, axis=0)
            
            steps = np.arange(args.n_steps)
            ax.plot(steps, mean, label=mem_type, color=colors[mem_type], linewidth=2)
            ax.fill_between(steps, np.clip(mean - std, 0, 1), np.clip(mean + std, 0, 1), 
                            color=colors[mem_type], alpha=0.2)
            
        ax.axhline(0.25, color="gray", linestyle="--", linewidth=1, label="Random baseline")
        ax.set_title(f"Mode {'A (Direct)' if mode == 'A' else 'B (Counter-intuitive)'}")
        ax.set_xlabel("Step")
        ax.set_ylim(0, 1.05)
        ax.grid(alpha=0.3)

    axes[0].set_ylabel(f"Accuracy (MA, window={args.window})")
    axes[0].legend(loc="lower right")

    fig.suptitle(f"Decision-Oriented vs Semantic Memory (K={args.k_mem}, Runs={args.n_runs})", fontsize=14)
    fig.tight_layout()
    fig.savefig("results_plot.png", dpi=150)

    for mode in ["A", "B"]:
        print(f"\nMode {mode}")
        for mem in ["Semantic", "Decision"]:
            data = np.array(results[mode][mem])
            print(f"{mem:10s} | Overall: {np.nanmean(data):.3f} | Last-{args.window}: {np.nanmean(data[:, -args.window:]):.3f}")

if __name__ == "__main__":
    main()