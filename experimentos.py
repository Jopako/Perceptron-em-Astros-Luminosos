# experimentos.py
# Gera TODAS as tabelas e gráficos do relatório em uma única execução.
# Uso: python experimentos.py   (fotos em images/1.webp ... images/5.webp)
# Saídas na pasta resultados/

import csv
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

# ============ CONFIG ============
IMG_TRAIN = 1
IMG_TEST = [2, 3, 4, 5]
OUT = Path("resultados")
SEED = 42
REPS = 10                 # repetições com ruídos diferentes
N_POS = 300
N_PER_NEG = 75            # 4 famílias x 75 = 300 negativos
POISSON_SCALE = 3.0
STAR_THRESH = 180
BASE_THRESH = 200
ETA = 0.1
EPOCHS = 200
SIGMAS = [8, 15, 25, 40]
SIGMA_REF = 15            # ablação e teste cego
NAMES = ["max", "mean", "std", "symmetry"]
TYPES = ["estrela", "easy", "hot_aleatorio", "hot_central", "flat"]
ABLATION = [[0], [3], [2], [0, 3], [0, 2, 3], [0, 1, 2, 3]]


# ---------- Dados ----------
def build_dataset(n_img, patch):
    """Retorna recortes limpos, rótulos, tipo de cada recorte, grupo (origem) e nº de candidatas."""
    path = f"images/{n_img}.webp"
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    rng = np.random.default_rng([SEED, n_img, patch])
    H, W = img.shape
    half = patch // 2

    def crop(cy, cx):
        return img[cy-half:cy+half+1, cx-half:cx+half+1].copy()

    # Positivos: candidatas por limiar (rótulo automático, não revisado à mão)
    bright = (img > STAR_THRESH).astype(np.uint8)
    bright = cv2.dilate(bright, np.ones((patch, patch), np.uint8))
    n_lab, lab = cv2.connectedComponents(bright)
    centers = []
    for k in range(1, n_lab):
        ys, xs = np.nonzero(lab == k)
        weights = img[ys, xs].astype(np.float32) + 1e-3
        cy = int(np.average(ys, weights=weights))
        cx = int(np.average(xs, weights=weights))
        if half <= cy < H - half and half <= cx < W - half:
            centers.append((cy, cx))
    if len(centers) < 50:
        raise ValueError(f"{path}: só {len(centers)} candidatas (mínimo: 50)")

    # Usa todas as candidatas antes de repetir alguma
    idx = []
    while len(idx) < N_POS:
        idx.extend(rng.permutation(len(centers))[:N_POS - len(idx)])
    patches = [crop(*centers[i]) for i in idx]
    types = ["estrela"] * N_POS
    keys = [p.tobytes() for p in patches]

    # Negativos easy: da própria foto, sem pixel acima do limiar de estrela
    count = 0
    while count < N_PER_NEG:
        p = crop(rng.integers(half, H - half), rng.integers(half, W - half))
        if p.max() > STAR_THRESH:
            continue
        patches.append(p)
        types.append("easy")
        # recortes idênticos (ex.: fundo todo preto) ficam no mesmo grupo
        keys.append(p.tobytes())
        count += 1

    def hot(central):
        p = rng.uniform(0, 20, (patch, patch))
        if central:
            p[half, half] = rng.uniform(200, 255)
        else:
            for _ in range(rng.integers(1, 4)):
                p[rng.integers(patch), rng.integers(patch)] = rng.uniform(200, 255)
        return p.astype(np.uint8)

    def flat():
        p = rng.uniform(100, 180) + rng.uniform(-10, 10, (patch, patch))
        return np.clip(p, 0, 255).astype(np.uint8)

    for name, make in [("hot_aleatorio", lambda: hot(False)),
                       ("hot_central", lambda: hot(True)),
                       ("flat", flat)]:
        for _ in range(N_PER_NEG):
            p = make()
            patches.append(p)
            types.append(name)
            keys.append(p.tobytes())

    ids = {}
    groups = np.array([ids.setdefault(k, len(ids)) for k in keys])
    types = np.array(types)
    y = (types == "estrela").astype(int)
    return patches, y, types, groups, len(centers)


# ---------- Ruído e features ----------
def featurize(patches, sigma, seed):
    rng = np.random.default_rng(seed)
    size = patches[0].shape[0]
    half = size // 2
    yy, xx = np.mgrid[0:size, 0:size]
    dist = np.hypot(yy - half, xx - half)
    inner = dist <= (0.5 if size == 5 else 1.0)
    outer = dist >= (1.5 if size == 5 else 2.0)

    X = []
    for clean in patches:
        p = rng.poisson(clean / POISSON_SCALE) * POISSON_SCALE
        p = np.clip(p + rng.normal(0, sigma, p.shape), 0, 255)
        c, o = p[inner].mean(), p[outer].mean()
        contrast = (c - o) / (c + o + 1e-6)
        X.append([p.max() / 255, p.mean() / 255, min(p.std() / 100, 1.0),
                  (contrast + 1) / 2])
    return np.array(X)


# ---------- Modelos ----------
def add_bias(X):
    return np.hstack([X, np.ones((len(X), 1))])


def train(X, y, seed):
    """Perceptron. Retorna pesos, se convergiu (uma época sem erros) e nº de épocas."""
    rng = np.random.default_rng(seed)
    Xb = add_bias(X)
    w = rng.normal(0, 0.01, Xb.shape[1])
    for epoch in range(1, EPOCHS + 1):
        errors = 0
        for i in rng.permutation(len(y)):
            pred = int(Xb[i] @ w >= 0)
            if pred != y[i]:
                w += ETA * (y[i] - pred) * Xb[i]
                errors += 1
        if errors == 0:
            return w, True, epoch
    return w, False, EPOCHS


def predict(w, X):
    return (add_bias(X) @ w >= 0).astype(int)


def baseline(X):
    return (X[:, 0] > BASE_THRESH / 255).astype(int)


def by_type(correct, types):
    return [correct[types == t].mean() for t in TYPES]


convergence_log = []


def cross_validate(X, y, types, groups, cols, rep, label):
    """5-fold estratificado e agrupado: cópias do mesmo recorte nunca se separam."""
    pred_p = np.empty_like(y)
    pred_b = baseline(X)
    accs_p, accs_b, weights, fp_b, test_sizes = [], [], [], [], []
    kf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + rep)
    for fold, (tr, te) in enumerate(kf.split(X, y, groups), 1):
        assert not set(groups[tr]) & set(groups[te]), "vazamento entre treino e teste"
        w, ok, epochs = train(X[tr][:, cols], y[tr], [SEED, rep, fold])
        pred_p[te] = predict(w, X[te][:, cols])
        accs_p.append((pred_p[te] == y[te]).mean())
        accs_b.append((pred_b[te] == y[te]).mean())
        weights.append(w)
        fp_b.append(int(((pred_b[te] == 1) & (y[te] == 0)).sum()))
        test_sizes.append(len(te))
        train_acc = (predict(w, X[tr][:, cols]) == y[tr]).mean()
        convergence_log.append([label, rep, fold, int(ok), epochs, round(train_acc, 4)])
    return dict(acc_p=np.mean(accs_p), acc_b=np.mean(accs_b),
                types_p=by_type(pred_p == y, types),
                types_b=by_type(pred_b == y, types),
                w=np.mean(weights, axis=0),
                fp_b=fp_b, test_sizes=test_sizes)


# ---------- Saída ----------
def save_table(name, header, rows):
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)
    cells = [header] + [[str(c) for c in r] for r in rows]
    widths = [max(len(str(r[i])) for r in cells) for i in range(len(header))]
    print(f"\n== {name} ==")
    for r in cells:
        print("  ".join(str(c).ljust(n) for c, n in zip(r, widths)))


def pct(values):
    return f"{100 * np.mean(values):.1f}"


def save_fig(name):
    plt.tight_layout()
    plt.savefig(OUT / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close()


def best_threshold(x, y):
    """Limiar sobre um único atributo com a maior acurácia nos dados recebidos."""
    values = np.unique(x)
    cuts = np.concatenate([[values[0] - 1], (values[:-1] + values[1:]) / 2, [values[-1] + 1]])
    acc = [((x > c).astype(int) == y).mean() for c in cuts]
    return cuts[int(np.argmax(acc))]


def max_only_diagnostic(patches, y, groups):
    """Diagnóstico da ablação com max: limiar ajustado em cada fold de treino,
    avaliado no fold de teste, com os mesmos ruídos e folds da ablação.
    Não é o baseline do projeto, que usa o limiar fixo."""
    accs = []
    for r in range(REPS):
        X = featurize(patches, SIGMA_REF, [SEED, r, SIGMA_REF])
        kf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED + r)
        folds = []
        for tr, te in kf.split(X, y, groups):
            cut = best_threshold(X[tr, 0], y[tr])
            folds.append(((X[te, 0] > cut).astype(int) == y[te]).mean())
        accs.append(np.mean(folds))
    return accs


def symmetry_by_type(patches, types):
    """Média da feature symmetry por tipo de recorte em SIGMA_REF (média das repetições)."""
    means = []
    for r in range(REPS):
        X = featurize(patches, SIGMA_REF, [SEED, r, SIGMA_REF])
        means.append([X[types == t, 3].mean() for t in TYPES])
    return np.mean(means, axis=0)


def feature_label(cols):
    return " + ".join(NAMES[c] for c in cols)


def save_error_example(w, patches, types, X):
    """Exemplo de erro: a estrela perdida com soma ponderada mediana entre os erros.
    Salva os valores e uma ampliação da região (sem o ruído adicionado)."""
    score = add_bias(X) @ w
    missed = np.flatnonzero((types == "estrela") & (score < 0))
    if len(missed) == 0:
        return
    i = sorted(missed, key=lambda k: score[k])[len(missed) // 2]
    clean = patches[i]
    half = clean.shape[0] // 2
    gray = cv2.imread("images/3.webp", cv2.IMREAD_GRAYSCALE)
    found = cv2.matchTemplate(gray, clean, cv2.TM_SQDIFF)
    top, left = np.unravel_index(found.argmin(), found.shape)
    row, col = int(top) + half, int(left) + half

    color = cv2.imread("images/3.webp")
    m = 30  # margem em volta do centro
    view = np.pad(color, ((m, m), (m, m), (0, 0)))[row:row + 2*m + 1, col:col + 2*m + 1]
    view = cv2.resize(view, None, fx=6, fy=6, interpolation=cv2.INTER_NEAREST)
    a, b = (m - half) * 6, (m + half + 1) * 6
    cv2.rectangle(view, (a, a), (b, b), (0, 255, 0), 1)
    cv2.imwrite(str(OUT / "exemplo_erro.png"), view)

    save_table("9_exemplo_erro",
               ["linha", "coluna"] + NAMES + ["soma_ponderada", "baseline"],
               [[row, col] + [f"{v:.3f}" for v in X[i]]
                + [f"{score[i]:.3f}", int(baseline(X[i:i+1])[0])]])


def main():
    OUT.mkdir(exist_ok=True)
    data = {p: build_dataset(IMG_TRAIN, p) for p in (5, 7)}
    patches, y, types, groups, n_cand = data[7]
    print(f"Imagem de treino: {n_cand} candidatas | "
          f"{len(set(groups[y == 1]))} positivos distintos em {y.sum()} | "
          f"{REPS} repetições")

    # 1) Varredura de ruído (também fornece pesos e acerto por tipo)
    sweep = {}
    for s in SIGMAS:
        sweep[s] = [cross_validate(featurize(patches, s, [SEED, r, s]), y, types, groups,
                                   [0, 1, 2, 3], r, f"ruido_s{s}") for r in range(REPS)]

    rows = []
    for s in SIGMAS:
        a = np.array([r["acc_p"] for r in sweep[s]])
        b = np.array([r["acc_b"] for r in sweep[s]])
        rows.append([s, pct(b), f"{100*b.std():.1f}", pct(a), f"{100*a.std():.1f}"])
    save_table("1_ruido", ["sigma", "baseline_%", "dp_baseline", "perceptron_%", "dp_perceptron"], rows)

    rows = []
    for s in SIGMAS:
        for model, key in [("baseline", "types_b"), ("perceptron", "types_p")]:
            m = np.mean([r[key] for r in sweep[s]], axis=0)
            rows.append([s, model] + [f"{100*v:.1f}" for v in m])
    save_table("2_acerto_por_tipo", ["sigma", "modelo"] + TYPES, rows)

    rows = []
    for s in SIGMAS:
        W = np.array([r["w"] for r in sweep[s]])
        rows.append([s] + [f"{v:.3f}" for v in W.mean(0)])
    save_table("3_pesos", ["sigma"] + NAMES + ["bias"], rows)

    rows = []
    for s in SIGMAS:
        fp = [v for r in sweep[s] for v in r["fp_b"]]
        sizes = [v for r in sweep[s] for v in r["test_sizes"]]
        rows.append([s, f"{np.mean(fp):.1f}", min(fp), max(fp),
                     f"{np.mean(sizes):.0f}", min(sizes), max(sizes)])
    save_table("10_falsos_positivos_baseline",
               ["sigma", "fp_media_por_fold", "fp_min", "fp_max",
                "recortes_teste_media", "recortes_teste_min", "recortes_teste_max"], rows)

    save_table("11_simetria_por_tipo", ["sigma"] + TYPES,
               [[SIGMA_REF] + [f"{v:.2f}" for v in symmetry_by_type(patches, types)]])

    fig, axes = plt.subplots(1, 4, figsize=(14, 3.5))
    for i, ax in enumerate(axes):
        W = np.array([[r["w"][i] for r in sweep[s]] for s in SIGMAS])
        ax.errorbar(SIGMAS, W.mean(1), yerr=W.std(1), fmt="o-", capsize=4, color=f"C{i}")
        ax.axhline(0, color="black", lw=0.5, ls="--")
        ax.set_title(NAMES[i]); ax.set_xlabel("σ"); ax.grid(alpha=0.3)
    axes[0].set_ylabel("Peso (média dos folds)")
    fig.suptitle(f"Pesos por σ: média ± desvio de {REPS} repetições")
    save_fig("pesos_por_sigma")

    plt.figure(figsize=(7, 4.5))
    for key, marker, label in [("acc_b", "o", f"Baseline (max>{BASE_THRESH})"),
                               ("acc_p", "s", "Perceptron")]:
        V = np.array([[r[key] for r in sweep[s]] for s in SIGMAS])
        plt.errorbar(SIGMAS, V.mean(1), yerr=V.std(1), fmt=f"{marker}-", capsize=4, label=label)
    plt.xlabel("σ do ruído gaussiano (treino e teste)"); plt.ylabel("Acurácia")
    plt.title(f"5-fold agrupado, média ± desvio de {REPS} repetições")
    plt.ylim(0.5, 1.02); plt.legend(); plt.grid(alpha=0.3)
    save_fig("acuracia_vs_sigma")

    # 2) Ablação: mesmos dados, ruídos e folds da varredura em SIGMA_REF
    abl = []
    for cols in ABLATION:
        if cols == [0, 1, 2, 3]:
            res = sweep[SIGMA_REF]
        else:
            res = [cross_validate(featurize(patches, SIGMA_REF, [SEED, r, SIGMA_REF]), y, types,
                                  groups, cols, r, "ablacao_" + "_".join(NAMES[c] for c in cols))
                   for r in range(REPS)]
        abl.append([r["acc_p"] for r in res])
    base_ref = np.mean([r["acc_b"] for r in sweep[SIGMA_REF]])
    labels = [feature_label(c) for c in ABLATION]
    save_table("4_ablacao", ["features", "acuracia_%", "dp"],
               [[n, pct(v), f"{100*np.std(v):.1f}"] for n, v in zip(labels, abl)])

    diag = max_only_diagnostic(patches, y, groups)
    save_table("12_diagnostico_max", ["modelo", "acuracia_%", "dp"],
               [["perceptron so com max", pct(abl[0]), f"{100*np.std(abl[0]):.1f}"],
                ["limiar em max ajustado no treino", pct(diag), f"{100*np.std(diag):.1f}"],
                ["limiar fixo max>200", f"{100*base_ref:.1f}",
                 f"{100*np.std([r['acc_b'] for r in sweep[SIGMA_REF]]):.1f}"]])

    plt.figure(figsize=(9, 4.5))
    means = [np.mean(v) for v in abl]
    errs = [np.std(v) for v in abl]
    plt.barh(labels, means, xerr=errs, capsize=4, alpha=0.75)
    for i, (m, e) in enumerate(zip(means, errs)):
        plt.text(m + e + 0.008, i, f"{100*m:.1f}%", va="center", fontsize=9)
    plt.axvline(base_ref, color="gray", ls="--", label=f"Baseline ({100*base_ref:.1f}%)")
    plt.xlim(0.5, 1.05); plt.xlabel(f"Acurácia (σ={SIGMA_REF})")
    plt.title("Ablação de features"); plt.legend(loc="lower right")
    save_fig("ablacao_features")

    # 3) PATCH=5 vs PATCH=7
    p5, y5, t5, g5, _ = data[5]
    res5 = {s: [cross_validate(featurize(p5, s, [SEED, r, s]), y5, t5, g5,
                               [0, 1, 2, 3], r, f"patch5_s{s}")["acc_p"] for r in range(REPS)]
            for s in SIGMAS}
    res7 = {s: [r["acc_p"] for r in sweep[s]] for s in SIGMAS}
    save_table("5_patch", ["sigma", "patch5_%", "dp5", "patch7_%", "dp7"],
               [[s, pct(res5[s]), f"{100*np.std(res5[s]):.1f}",
                 pct(res7[s]), f"{100*np.std(res7[s]):.1f}"] for s in SIGMAS])
    plt.figure(figsize=(7, 4.5))
    for res, name, marker in [(res5, "PATCH=5", "o"), (res7, "PATCH=7", "s")]:
        plt.errorbar(SIGMAS, [np.mean(res[s]) for s in SIGMAS],
                     yerr=[np.std(res[s]) for s in SIGMAS], fmt=f"{marker}-", capsize=4, label=name)
    plt.xlabel("σ"); plt.ylabel("Acurácia"); plt.title("Tamanho do recorte")
    plt.ylim(0.7, 1.01); plt.legend(); plt.grid(alpha=0.3)
    save_fig("patch_comparison")

    # 4) Teste cego: treina com todos os recortes da imagem 1
    tests = {n: build_dataset(n, 7) for n in IMG_TEST}
    scores = {n: [] for n in IMG_TEST}
    for r in range(REPS):
        X = featurize(patches, SIGMA_REF, [SEED, r, SIGMA_REF])
        w, ok, epochs = train(X, y, [SEED, r, 0])
        convergence_log.append(["teste_cego", r, 0, int(ok), epochs,
                                round((predict(w, X) == y).mean(), 4)])
        for n in IMG_TEST:
            pt, yt, tt, _, _ = tests[n]
            Xt = featurize(pt, SIGMA_REF, [SEED, r, 1000 + n])
            ok_p, ok_b = predict(w, Xt) == yt, baseline(Xt) == yt
            if n == 3 and r == 0:
                save_error_example(w, pt, tt, Xt)
            scores[n].append((ok_b.mean(), ok_p.mean(), by_type(ok_b, tt), by_type(ok_p, tt)))

    rows, rows_type = [], []
    for n in IMG_TEST:
        b = np.array([s[0] for s in scores[n]])
        a = np.array([s[1] for s in scores[n]])
        rows.append([n, tests[n][4], pct(b), f"{100*b.std():.1f}", pct(a), f"{100*a.std():.1f}",
                     f"{100*a.min():.1f}", f"{100*a.max():.1f}"])
        for model, k in [("baseline", 2), ("perceptron", 3)]:
            m = np.mean([s[k] for s in scores[n]], axis=0)
            rows_type.append([n, model] + [f"{100*v:.1f}" for v in m])
    save_table("6_teste_cego", ["imagem", "candidatas", "baseline_%", "dp_baseline",
                                "perceptron_%", "dp_perceptron",
                                "perceptron_min_%", "perceptron_max_%"], rows)
    save_table("7_teste_cego_por_tipo", ["imagem", "modelo"] + TYPES, rows_type)

    rows = []
    for n in [IMG_TRAIN] + IMG_TEST:
        gray = cv2.imread(f"images/{n}.webp", cv2.IMREAD_GRAYSCALE)
        clean, labels, _, grp, candidates = data[7] if n == IMG_TRAIN else tests[n]
        rows.append([n, gray.shape[1], gray.shape[0], f"{np.median(gray):.0f}",
                     candidates, len(set(grp[labels == 1]))])
    save_table("13_imagens", ["imagem", "largura", "altura", "mediana_cinza",
                              "candidatas", "positivos_distintos"], rows)

    # 5) Convergência
    with open(OUT / "convergencia_detalhada.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["experimento", "repeticao", "fold", "convergiu", "epocas", "acuracia_treino"])
        writer.writerows(convergence_log)
    rows = []
    for label in dict.fromkeys(row[0] for row in convergence_log):
        sel = [row for row in convergence_log if row[0] == label]
        rows.append([label, f"{sum(r[3] for r in sel)}/{len(sel)}",
                     f"{100*np.mean([r[5] for r in sel]):.1f}"])
    save_table("8_convergencia", ["experimento", "convergiram", "acuracia_treino_%"], rows)


if __name__ == "__main__":
    main()
