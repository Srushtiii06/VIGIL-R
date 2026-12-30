
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_torch_seed(s):
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


def _subsample(X, m, seed):
    if m is None or len(X) <= m:
        return X
    return X[np.random.default_rng(seed).choice(len(X), m, replace=False)]


def _batches(n, bs, gen):
    perm = torch.randperm(n, generator=gen)
    for i in range(0, n, bs):
        yield perm[i:i + bs]


def _tt(a):
    return torch.as_tensor(
        np.ascontiguousarray(a),
        dtype=torch.float32,
        device=DEVICE
    )


# ---------------- MLP ----------------

class MLP(nn.Module):
    def __init__(self, d, p1=0.25, p2=0.20):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, 256),
            nn.ReLU(),
            nn.Dropout(p1),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(p2),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def mlp_predict(m, X, bs=8192):
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(
                torch.sigmoid(m(_tt(X[i:i + bs]))).cpu().numpy()
            )
    return np.concatenate(out).astype(np.float32)


def train_mlp(Xtr, ytr, Xes, yes, seed, epochs):
    set_torch_seed(seed)
    m = MLP(Xtr.shape[1]).to(DEVICE)

    Xt = _tt(Xtr)
    yt = _tt(ytr)

    pw = torch.tensor(
        float(np.sqrt((ytr == 0).sum() / max(1, (ytr == 1).sum()))),
        device=DEVICE
    )

    opt = torch.optim.AdamW(
        m.parameters(), lr=1e-3, weight_decay=1e-4
    )
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)

    gen = torch.Generator().manual_seed(seed)
    best = (-1.0, None)

    for ep in range(epochs):
        m.train()

        for idx in _batches(len(Xt), 2048, gen):
            idx = idx.to(DEVICE)
            opt.zero_grad()
            lossf(m(Xt[idx]), yt[idx]).backward()
            opt.step()

        ap = average_precision_score(yes, mlp_predict(m, Xes))

        if ap > best[0]:
            best = (
                ap,
                {k: v.detach().clone() for k, v in m.state_dict().items()}
            )

    m.load_state_dict(best[1])
    m.eval()
    return m


def mc_dropout_predict(m, X, passes, bs=8192):
    """Repeated stochastic forward passes. Returns mean and variance."""
    m.train()
    outs = []

    with torch.no_grad():
        for _ in range(passes):
            outs.append(
                np.concatenate([
                    torch.sigmoid(m(_tt(X[i:i + bs]))).cpu().numpy()
                    for i in range(0, len(X), bs)
                ])
            )

    m.eval()
    a = np.stack(outs)
    return a.mean(0).astype(np.float32), a.var(0).astype(np.float32)


# ---------------- AUTOENCODER ----------------

class AE(nn.Module):
    def __init__(self, d):
        super().__init__()
        h1 = int(min(256, max(32, d // 2)))
        h2 = max(16, h1 // 4)

        self.net = nn.Sequential(
            nn.Linear(d, h1),
            nn.ReLU(),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Linear(h2, h1),
            nn.ReLU(),
            nn.Linear(h1, d)
        )

    def forward(self, x):
        return self.net(x)


def train_ae(Xl, seed, epochs, max_rows):
    set_torch_seed(seed)
    X = _tt(_subsample(Xl, max_rows, seed))
    m = AE(X.shape[1]).to(DEVICE)

    opt = torch.optim.Adam(
        m.parameters(), lr=1e-3, weight_decay=1e-5
    )
    gen = torch.Generator().manual_seed(seed)

    for ep in range(epochs):
        m.train()

        for idx in _batches(len(X), 1024, gen):
            idx = idx.to(DEVICE)
            opt.zero_grad()
            ((m(X[idx]) - X[idx]) ** 2).mean().backward()
            opt.step()

    m.eval()
    return m


def ae_score(m, X, bs=8192):
    m.eval()
    out = []

    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = _tt(X[i:i + bs])
            out.append(((m(xb) - xb) ** 2).mean(1).cpu().numpy())

    return np.concatenate(out).astype(np.float32)


# ---------------- DEEP SVDD ----------------

class SVDDNet(nn.Module):
    def __init__(self, d, h=128, z=32):
        super().__init__()

        self.enc = nn.Sequential(
            nn.Linear(d, h, bias=False),
            nn.LeakyReLU(),
            nn.Linear(h, z, bias=False)
        )

        self.dec = nn.Sequential(
            nn.Linear(z, h, bias=False),
            nn.LeakyReLU(),
            nn.Linear(h, d, bias=False)
        )


def train_svdd(Xl, seed, epochs, max_rows):
    """Deep SVDD: pretrain representation, then minimise distance to centre."""
    set_torch_seed(seed)
    X = _tt(_subsample(Xl, max_rows, seed))
    net = SVDDNet(X.shape[1]).to(DEVICE)

    gen = torch.Generator().manual_seed(seed)
    pre = max(2, epochs // 3)

    opt = torch.optim.Adam(
        net.parameters(), lr=1e-3, weight_decay=1e-6
    )

    for ep in range(pre):
        for idx in _batches(len(X), 1024, gen):
            idx = idx.to(DEVICE)
            opt.zero_grad()
            ((net.dec(net.enc(X[idx])) - X[idx]) ** 2).mean().backward()
            opt.step()

    with torch.no_grad():
        c = torch.cat([
            net.enc(X[i:i + 8192])
            for i in range(0, len(X), 8192)
        ]).mean(0)

        c[(c.abs() < 0.1) & (c < 0)] = -0.1
        c[(c.abs() < 0.1) & (c >= 0)] = 0.1

    opt = torch.optim.Adam(
        net.enc.parameters(), lr=1e-3, weight_decay=1e-6
    )

    for ep in range(max(1, epochs - pre)):
        for idx in _batches(len(X), 1024, gen):
            idx = idx.to(DEVICE)
            opt.zero_grad()
            ((net.enc(X[idx]) - c) ** 2).sum(1).mean().backward()
            opt.step()

    net.eval()
    return net, c


def svdd_score(model, X, bs=8192):
    net, c = model
    out = []

    with torch.no_grad():
        for i in range(0, len(X), bs):
            out.append(
                ((net.enc(_tt(X[i:i + bs])) - c) ** 2)
                .sum(1).cpu().numpy()
            )

    return np.concatenate(out).astype(np.float32)


# ---------------- UTILITIES ----------------

def n_params(m):
    model = m[0] if isinstance(m, tuple) else m
    return int(sum(p.numel() for p in model.parameters()))


print("torch", torch.__version__, "| device:", DEVICE)
