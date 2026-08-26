import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

cell_types = [
    "Colorectal cancer cells", "T cells", "Epithelial cells", "Mast cells",
    "Macrophages", "Fibroblast cells", "Endothelial cells", "B cells"
]

n = len(cell_types)
DATA_DIR = "."
EPS = 1e-10


def normalize(series):
    s_min, s_max = series.min(), series.max()
    if s_max == s_min:
        return pd.Series([1.0] * len(series), index=series.index)
    return (series - s_min) / (s_max - s_min)


def harmonic(a, b):
    return 2.0 / ((1.0 / (a + EPS)) + (1.0 / (b + EPS)))

def harmonic3(a, b, c):
    return 3.0 / ((1.0 / (a + EPS)) + (1.0 / (b + EPS)) + (1.0 / (c + EPS)))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def iqr(series):
    q75, q25 = np.percentile(series, [75, 25])
    scale = q75 - q25
    if scale == 0:
        std = np.std(series)
        return std if std > 0 else 1.0
    return scale


def otsu_threshold(values, bins=256):
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return 1.0
    v_min, v_max = v.min(), v.max()
    if v_max == v_min:
        return v_max
    hist, bin_edges = np.histogram(v, bins=bins, range=(v_min, v_max))
    hist = hist.astype(float)
    prob = hist / (hist.sum() + EPS)
    omega = np.cumsum(prob)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    mu = np.cumsum(prob * bin_centers)
    mu_t = mu[-1]
    sigma_b2 = (mu_t * omega - mu) ** 2 / (omega * (1.0 - omega) + EPS)
    idx = int(np.argmax(sigma_b2))
    return bin_centers[idx]


def _gauss(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / (sigma + EPS)) ** 2) / (np.sqrt(2.0 * np.pi) * (sigma + EPS))

def gmm2_threshold(values, iters=50):
    v = np.asarray(values, dtype=float)
    if v.size == 0:
        return 1.0, np.zeros(0)
    mu1, mu2 = np.percentile(v, [30, 70])
    s = np.std(v) + EPS
    sig1 = s * 0.5
    sig2 = s * 0.5
    pi = 0.5
    for _ in range(iters):
        p1 = pi * _gauss(v, mu1, sig1)
        p2 = (1.0 - pi) * _gauss(v, mu2, sig2)
        g1 = p1 / (p1 + p2 + EPS)
        g2 = 1.0 - g1
        mu1 = np.sum(g1 * v) / (np.sum(g1) + EPS)
        mu2 = np.sum(g2 * v) / (np.sum(g2) + EPS)
        sig1 = np.sqrt(np.sum(g1 * (v - mu1) ** 2) / (np.sum(g1) + EPS) + EPS)
        sig2 = np.sqrt(np.sum(g2 * (v - mu2) ** 2) / (np.sum(g2) + EPS) + EPS)
        pi = np.mean(g1)
    thr = 0.5 * (min(mu1, mu2) + max(mu1, mu2))
    return thr, (g2 if mu2 > mu1 else g1)

pair_data = {}
for i in range(n):
    for j in range(n):
        pair_id = f"{i}{j}"
        try:
            mult_df = pd.read_csv(f"{DATA_DIR}/mult_list{pair_id}.csv", header=None, names=["LR", "mult"])
            spec_df = pd.read_csv(f"{DATA_DIR}/spec_list{pair_id}.csv", header=None, names=["LR", "spec"])
            cll_df = pd.read_csv(f"{DATA_DIR}/cll_list{pair_id}.csv", header=None, names=["LR", "cll"])
            cll_df = cll_df.drop_duplicates(subset=["LR"], keep="first")
            df = mult_df.merge(spec_df, on="LR").merge(cll_df, on="LR")
            if df.empty:
                continue
            mult_vals = df["mult"].astype(float)
            spec_vals = df["spec"].astype(float)
            cll_vals = df["cll"].astype(float)
            n_mult = normalize(mult_vals)
            n_spec = normalize(spec_vals)
            n_cll = normalize(cll_vals)
            vote_mean = (n_mult + n_spec + n_cll) / 3.0
            vote_std = np.std(np.vstack([n_mult, n_spec, n_cll]), axis=0)
            vote = np.clip(vote_mean * (1.0 - vote_std), 0.0, 1.0)
            pair_data[pair_id] = pd.DataFrame({
                "LR": df["LR"].values,
                "vote": vote
            })
        except Exception:
            continue

if not pair_data:
    raise ValueError("No valid pair data found in the current directory.")



pair_scores = {}
pair_lr_scores = {}
for pair_id, df in pair_data.items():
    V = np.asarray(df["vote"].values, dtype=float)
    S = V
    thr_S, _ = gmm2_threshold(S)
    selected = (S >= thr_S).astype(int)
    pair_scores[pair_id] = S
    pair_lr_scores[pair_id] = pd.DataFrame({
        "LR": df["LR"].values,
        "sep": S,
        "selected": selected
    })

sep_strength_matrix = np.zeros((n, n))

top_rows = []
pair_top3 = []
for i in range(n):
    for j in range(n):
        pair_id = f"{i}{j}"
        if pair_id not in pair_scores:
            continue
        lr_df = pair_lr_scores[pair_id]
        sep_strength_matrix[i, j] = lr_df.loc[lr_df["selected"] == 1, "sep"].sum()
        pair_lr_scores[pair_id].to_csv(f"sep_list{pair_id}.csv", index=False, header=False)
        selected_rows = lr_df.loc[lr_df["selected"] == 1, ["LR", "sep"]].copy()
        if not selected_rows.empty:
            selected_rows.insert(0, "pair", pair_id)
            top_rows.append(selected_rows)
        mask = lr_df["selected"].values == 1
        if np.any(mask):
            df2 = pd.DataFrame({
                "LR": lr_df.loc[mask, "LR"].values,
                "sep": lr_df.loc[mask, "sep"].values
            })
            top3 = df2.sort_values("sep", ascending=False).head(3)
            top3.insert(0, "pair", pair_id)
            pair_top3.append(top3[["pair", "LR", "sep"]])

for i in range(n):
    for j in range(n):
        with open("sep_score.txt", "a") as f:
            f.write(f"sep_strength{i}{j} = {sep_strength_matrix[i, j]:.6f}\n")

sep_strength_df = pd.DataFrame(sep_strength_matrix, index=cell_types, columns=cell_types)
sep_strength_df.to_csv("colorectal_sep_strength.csv")

if top_rows:
    top_all = pd.concat(top_rows, ignore_index=True)
    top_all = top_all.sort_values(by="sep", ascending=False)
    top_all = top_all.drop_duplicates(subset=["LR"], keep="first")
    top150 = top_all.head(150)
    top150.to_csv("colorectal_sep_top150_lr.csv", index=False)
if pair_top3:
    df_top3 = pd.concat(pair_top3, ignore_index=True)
    df_top3.to_csv("per_pair_top3.csv", index=False)
    g = df_top3.groupby("LR")["pair"].agg(list)
    dup = pd.DataFrame({"LR": g.index, "pairs": g.values})
    dup["count"] = dup["pairs"].apply(len)
    dup = dup[dup["count"] > 1]
    dup.to_csv("per_pair_top3_duplicates.csv", index=False)

plt.figure(figsize=(10, 8))
plt.imshow(sep_strength_matrix, cmap="viridis", aspect="auto")
plt.colorbar(label="SEP-Strength")
plt.xticks(range(n), cell_types, rotation=45, ha="right")
plt.yticks(range(n), cell_types)
plt.tight_layout()
plt.savefig("colorectal_sep_strength_heatmap.png", dpi=300)
plt.close()

print("SEP strength matrix saved to 'colorectal_sep_strength.csv'")
print("SEP top20 LR saved to 'colorectal_sep_top20_lr.csv'")
print("SEP strength heatmap saved to 'colorectal_sep_strength_heatmap.png'")
