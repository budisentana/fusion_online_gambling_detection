#!/usr/bin/env python3
"""
Re-run of the multimodal (visual + semantic) online-gambling page detector.

Written in November 2026 for the JCMM minor revision, as a fresh implementation of the
architecture described in the manuscript (Table "Deep Learning Model Sizing ... Hyperparameters"):
  * Text channel  : 7-step Indonesian normalization -> Word2Vec CBOW (128-d, window 5, min_count 2)
                    -> 2-layer Bi-LSTM (256 hidden units per direction, dropout 0.35) -> 512-d vector
  * Visual channel: ResNet34 (ImageNet weights), frozen feature extractor, 512-d vector
  * Fusion        : concatenation (1024-d) -> MLP 512 -> 128 -> 32 -> 1 (ReLU, sigmoid output)
  * Optimisation  : AdamW, learning rate 1e-4, batch size 32, up to 50 epochs (early stopping: patience 10 on validation accuracy)
Single-channel baselines (text only, visual only) use the same encoders and an MLP head.

Evaluation protocol: stratified 60:20:20 split (train/validation/test) with a recorded seed.
The best epoch is chosen on the VALIDATION split only; the TEST split is scored once per model.
Word2Vec is trained on the TRAINING split only. All three models share the same split.

Usage (see README_rerun.md):
  python run_experiment.py --check            # verify data and packages
  python run_experiment.py --quick            # 1 seed, 2 epochs: smoke test
  python run_experiment.py                    # full run: 3 seeds, up to 50 epochs, early stopping patience 10
"""
import argparse, copy, csv, json, os, platform, random, re, string, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from scipy.stats import beta, binomtest

HERE = Path(__file__).resolve().parent
RNG_NOTE = "CPU training is not bit-for-bit deterministic across machines; seeds are recorded for the split and initialisation."


# ----------------------------------------------------------------------------- data
def load_manifest(data_dir: Path) -> pd.DataFrame:
    m = pd.read_csv(data_dir / "manifest.csv")
    m = m.sort_values("id").reset_index(drop=True)
    return m


def read_texts(data_dir: Path, ids):
    out = []
    for i in ids:
        with open(data_dir / f"{i}.txt", "rb") as fh:
            out.append(fh.read().decode("utf-8", errors="replace"))
    return out


# ----------------------------------------------------------------------------- text normalisation
_STEM_CACHE = {}


def build_normalizer():
    from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
    from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory
    stemmer = StemmerFactory().create_stemmer()
    stop = set(StopWordRemoverFactory().get_stop_words())
    punct = re.compile(r"[^\w\s]", re.UNICODE)

    def normalize(text: str):
        t = text.lower()                                   # 1 case folding
        t = t.encode("ascii", "ignore").decode("ascii")    # 2 remove non-ASCII characters
        t = punct.sub("", t)                               # 3 remove punctuation
        t = re.sub(r"\s+", " ", t).strip()                 # 4 standardise whitespace
        toks = [w for w in t.split(" ") if w and w not in stop]   # 5 stopword removal
        toks = [w for w in toks if not any(c.isdigit() for c in w)]   # 6 drop tokens containing digits
        toks = [w for w in toks if len(w) > 1]
        out = []
        for w in toks:                                     # 7 stemming (cached per word)
            if w not in _STEM_CACHE:
                _STEM_CACHE[w] = stemmer.stem(w)
            out.append(_STEM_CACHE[w])
        return out
    return normalize


# ----------------------------------------------------------------------------- visual features
def extract_visual_features(data_dir: Path, ids, cache: Path, batch=32):
    if cache.exists():
        return np.load(cache)
    import torch
    from torchvision import models, transforms
    from PIL import Image
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    net = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
    net.fc = torch.nn.Identity()
    net.eval()
    tf = transforms.Compose([transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
    feats = []
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(ids), batch):
            xb = torch.stack([tf(Image.open(data_dir / f"{i}.jpg").convert("RGB")) for i in ids[s:s + batch]])
            feats.append(net(xb).numpy())
            print(f"  features {min(s + batch, len(ids))}/{len(ids)}  ({time.time() - t0:.0f}s)", flush=True)
    feats = np.concatenate(feats).astype(np.float32)
    np.save(cache, feats)
    return feats


# ----------------------------------------------------------------------------- split and metrics
def make_split(labels: np.ndarray, seed: int):
    idx = np.arange(len(labels))
    tr, tmp = train_test_split(idx, test_size=0.4, stratify=labels, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.5, stratify=labels[tmp], random_state=seed)
    return np.sort(tr), np.sort(va), np.sort(te)


def clopper_pearson(k, n, alpha=0.05):
    lo = 0.0 if k == 0 else beta.ppf(alpha / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - alpha / 2, k + 1, n - k)
    return float(lo), float(hi)


def metrics(y, pred):
    y = np.asarray(y); pred = np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    n = tp + tn + fp + fn
    div = lambda a, b: (a / b) if b else 0.0
    p_g, r_g = div(tp, tp + fp), div(tp, tp + fn)
    p_c, r_c = div(tn, tn + fn), div(tn, tn + fp)
    f = lambda p, r: div(2 * p * r, p + r)
    lo, hi = clopper_pearson(tp + tn, n)
    return dict(n=n, TP=tp, TN=tn, FP=fp, FN=fn, accuracy=div(tp + tn, n), acc_ci95_low=lo, acc_ci95_high=hi,
                gambling_precision=p_g, gambling_recall=r_g, gambling_f1=f(p_g, r_g),
                clean_precision=p_c, clean_recall=r_c, clean_f1=f(p_c, r_c))


def mcnemar_exact(y, pred_a, pred_b):
    y = np.asarray(y)
    a_ok = np.asarray(pred_a) == y; b_ok = np.asarray(pred_b) == y
    n01 = int((a_ok & ~b_ok).sum()); n10 = int((~a_ok & b_ok).sum())
    p = 1.0 if (n01 + n10) == 0 else float(binomtest(min(n01, n10), n01 + n10, 0.5).pvalue)
    return dict(a_right_b_wrong=n01, a_wrong_b_right=n10, p_exact_two_sided=p)


# ----------------------------------------------------------------------------- models
def build_torch_parts():
    import torch
    import torch.nn as nn

    class TextEncoder(nn.Module):
        def __init__(self, emb, hidden=256, layers=2, dropout=0.35):
            super().__init__()
            self.emb = nn.Embedding.from_pretrained(torch.tensor(emb, dtype=torch.float32), freeze=True, padding_idx=0)
            self.lstm = nn.LSTM(emb.shape[1], hidden, num_layers=layers, batch_first=True,
                                bidirectional=True, dropout=dropout)
            self.drop = nn.Dropout(dropout)

        def forward(self, x, lengths):
            e = self.emb(x)
            packed = nn.utils.rnn.pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
            _, (h, _) = self.lstm(packed)
            return self.drop(torch.cat([h[-2], h[-1]], dim=1))      # 512-d

    def mlp(dims, dropout=0.3):
        layers = []
        for i in range(len(dims) - 2):
            layers += [nn.Linear(dims[i], dims[i + 1]), nn.ReLU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(dims[-2], dims[-1]))
        return nn.Sequential(*layers)

    class Net(nn.Module):
        def __init__(self, mode, emb):
            super().__init__()
            self.mode = mode
            if mode in ("text", "fusion"):
                self.enc = TextEncoder(emb)
            if mode == "text":
                self.head = mlp([512, 128, 32, 1])
            elif mode == "visual":
                self.head = mlp([512, 128, 32, 1])
            else:
                self.head = mlp([1024, 512, 128, 32, 1])

        def forward(self, xt, lt, xv):
            if self.mode == "text":
                z = self.enc(xt, lt)
            elif self.mode == "visual":
                z = xv
            else:
                z = torch.cat([self.enc(xt, lt), xv], dim=1)
            return self.head(z).squeeze(1)

    return torch, nn, Net


def run_one_model(mode, D, split, seed, args, log):
    torch, nn, Net = build_torch_parts()
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)
    tr, va, te = split
    model = Net(mode, D["emb"])
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    lossf = nn.BCEWithLogitsLoss()
    X_t = torch.tensor(D["seq"], dtype=torch.long); L_t = torch.tensor(D["len"], dtype=torch.long)
    X_v = torch.tensor(D["vis"], dtype=torch.float32); y_t = torch.tensor(D["y"], dtype=torch.float32)

    def batch_logits(idx):
        return model(X_t[idx], L_t[idx], X_v[idx])

    def predict(idx):
        model.eval(); out = []
        with torch.no_grad():
            for s in range(0, len(idx), 128):
                out.append(torch.sigmoid(batch_logits(idx[s:s + 128])).numpy())
        return np.concatenate(out)

    best = dict(acc=-1, loss=1e9, epoch=0, state=None)
    stale = 0
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        for s in range(0, len(perm), args.batch):
            b = torch.tensor(perm[s:s + args.batch])
            opt.zero_grad()
            loss = lossf(batch_logits(b), y_t[b])
            loss.backward(); opt.step()
        pv = predict(torch.tensor(va))
        yv = D["y"][va]
        vloss = float(-np.mean(yv * np.log(pv + 1e-9) + (1 - yv) * np.log(1 - pv + 1e-9)))
        vacc = float(((pv >= 0.5).astype(int) == yv).mean())
        if vacc > best["acc"] or (vacc == best["acc"] and vloss < best["loss"]):
            best = dict(acc=vacc, loss=vloss, epoch=ep, state=copy.deepcopy(model.state_dict()))
            stale = 0
        else:
            stale += 1
        if args.patience and stale >= args.patience:
            log(f"    [{mode}] seed {seed} early stop at epoch {ep} (no validation improvement for {args.patience} epochs; best epoch {best['epoch']})")
            break
        if ep == 1 or ep % 10 == 0 or ep == args.epochs:
            log(f"    [{mode}] seed {seed} epoch {ep}/{args.epochs} val_acc={vacc:.4f} val_loss={vloss:.4f} ({time.time() - t0:.0f}s)")
    model.load_state_dict(best["state"])
    p_val = predict(torch.tensor(va)); p_test = predict(torch.tensor(te))   # test scored once, after selection
    return p_val, p_test, best["epoch"], best["acc"]


# ----------------------------------------------------------------------------- pipeline
def prepare_data(args, log):
    data_dir = Path(args.data); out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    m = load_manifest(data_dir)
    ids = m["id"].tolist(); y = m["label_gambling"].to_numpy().astype(int)
    log(f"Loaded {len(ids)} pages: {int(y.sum())} gambling, {int((1 - y).sum())} clean")
    tok_cache = out / "normalized_tokens.json"
    if tok_cache.exists():
        toks = json.load(open(tok_cache, encoding="utf-8"))
    else:
        norm = build_normalizer()
        raw = read_texts(data_dir, ids)
        toks = {i: norm(t) for i, t in zip(ids, raw)}
        json.dump(toks, open(tok_cache, "w", encoding="utf-8"))
    toks = [toks[i] for i in ids]
    log(f"Pages with no usable tokens after normalisation: {sum(1 for t in toks if not t)}")
    vis = extract_visual_features(data_dir, ids, out / "resnet34_features.npy")
    return ids, y, toks, vis


def build_sequences(toks, train_idx, seed, args):
    from gensim.models import Word2Vec
    w2v = Word2Vec(sentences=[toks[i] for i in train_idx if toks[i]], vector_size=128, window=5, min_count=2,
                   sg=0, workers=1, seed=seed, epochs=args.w2v_epochs)      # CBOW, trained on TRAIN split only
    vocab = {w: k + 1 for k, w in enumerate(w2v.wv.index_to_key)}
    emb = np.zeros((len(vocab) + 1, 128), dtype=np.float32)
    for w, k in vocab.items():
        emb[k] = w2v.wv[w]
    N = len(toks); seq = np.zeros((N, args.max_len), dtype=np.int64); ln = np.ones(N, dtype=np.int64)
    for i, t in enumerate(toks):
        ids_ = [vocab[w] for w in t if w in vocab][:args.max_len]
        if ids_:
            seq[i, :len(ids_)] = ids_; ln[i] = len(ids_)
    return emb, seq, ln, len(vocab)


def run_all(args):
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    logf = open(out / "run_log.txt", "a", encoding="utf-8")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    log(f"=== run started {time.strftime('%Y-%m-%d %H:%M:%S')}  args={vars(args)}")
    ids, y, toks, vis = prepare_data(args, log)
    summary = []
    for seed in args.seeds:
        log(f"--- seed {seed}")
        tr, va, te = make_split(y, seed)
        log(f"split sizes train/val/test = {len(tr)}/{len(va)}/{len(te)}; gambling in each = {int(y[tr].sum())}/{int(y[va].sum())}/{int(y[te].sum())}")
        pd.DataFrame({"id": ids, "split": ["train" if i in set(tr) else "val" if i in set(va) else "test" for i in range(len(ids))]}) \
            .to_csv(out / f"split_seed{seed}.csv", index=False)
        # visual features are standardised with TRAIN statistics only
        mu, sd = vis[tr].mean(0), vis[tr].std(0) + 1e-6
        vis_s = ((vis - mu) / sd).astype(np.float32)
        emb, seq, ln, V = build_sequences(toks, tr, seed, args)
        log(f"Word2Vec vocabulary (train split, min_count=2): {V} tokens")
        D = dict(emb=emb, seq=seq, len=ln, vis=vis_s, y=y)
        probs, epochs, rows = {}, {}, {}
        for mode in ("text", "visual", "fusion"):
            _, p_test, ep, vacc = run_one_model(mode, D, (tr, va, te), seed, args, log)
            probs[mode] = p_test; epochs[mode] = ep
            res = metrics(y[te], (p_test >= 0.5).astype(int)); res.update(model=mode, seed=seed, best_epoch=ep, val_accuracy=vacc)
            rows[mode] = res
            log(f"  {mode}: TEST acc={res['accuracy']:.4f} (TP={res['TP']} TN={res['TN']} FP={res['FP']} FN={res['FN']}) best epoch {ep}")
        pd.DataFrame({"id": [ids[i] for i in te], "y_true_gambling": y[te],
                      "p_text": probs["text"], "p_visual": probs["visual"], "p_fusion": probs["fusion"],
                      "pred_text": (probs["text"] >= .5).astype(int), "pred_visual": (probs["visual"] >= .5).astype(int),
                      "pred_fusion": (probs["fusion"] >= .5).astype(int)}).to_csv(out / f"test_predictions_seed{seed}.csv", index=False)
        mc = {f"{a}_vs_{b}": mcnemar_exact(y[te], (probs[a] >= .5).astype(int), (probs[b] >= .5).astype(int))
              for a, b in (("fusion", "text"), ("fusion", "visual"), ("text", "visual"))}
        json.dump(dict(seed=seed, metrics=rows, mcnemar=mc), open(out / f"metrics_seed{seed}.json", "w"), indent=2)
        summary += list(rows.values())
    df = pd.DataFrame(summary); df.to_csv(out / "metrics_all_seeds.csv", index=False)
    agg = df.groupby("model")[["accuracy", "gambling_precision", "gambling_recall", "gambling_f1"]].agg(["mean", "std"])
    agg.to_csv(out / "summary_mean_sd.csv")
    log("\nMean and SD over seeds (test split):\n" + agg.round(4).to_string())
    json.dump(dict(python=sys.version, platform=platform.platform(), note=RNG_NOTE, seeds=args.seeds,
                   packages=_versions()), open(out / "environment.json", "w"), indent=2)
    log("=== done")


def _versions():
    v = {}
    for m in ("numpy", "pandas", "scipy", "sklearn", "torch", "torchvision", "gensim", "Sastrawi"):
        try:
            v[m] = getattr(__import__(m), "__version__", "installed")
        except Exception:
            v[m] = "missing"
    return v


def check(args):
    print("Python", sys.version.split()[0]); print("Packages:", _versions())
    data_dir = Path(args.data)
    m = load_manifest(data_dir)
    n_jpg = len(list(data_dir.glob("*.jpg"))); n_txt = len(list(data_dir.glob("*.txt")))
    print(f"manifest rows={len(m)}  jpg={n_jpg}  txt={n_txt}  gambling={int(m.label_gambling.sum())}  clean={int((1 - m.label_gambling).sum())}")
    assert len(m) == n_jpg == n_txt == 868, "expected 868 pages"
    assert int(m.label_gambling.sum()) == 326, "expected 326 gambling pages"
    norm = build_normalizer()
    print("Normalizer test:", norm("PROMO!! Daftar Slot-Gacor dan Menangkan Hadiah 50.000 di Situs Resmi"))
    tr, va, te = make_split(m.label_gambling.to_numpy().astype(int), 42)
    print("split 42 sizes:", len(tr), len(va), len(te))
    print("CHECK OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(HERE / "prep_local"))
    ap.add_argument("--out", default=str(HERE / "results"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--patience", type=int, default=10, help="early stopping on validation accuracy (0 = off)")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-len", dest="max_len", type=int, default=150)
    ap.add_argument("--w2v-epochs", dest="w2v_epochs", type=int, default=20)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smoke test: seed 42 only, 2 epochs, writes to results_quick")
    a = ap.parse_args()
    if a.quick:
        a.seeds, a.epochs, a.out = [42], 2, str(HERE / "results_quick")
    check(a) if a.check else run_all(a)
