# -*- coding: utf-8 -*-
"""
================================================================================
 Interface de démonstration — Projet Deep Learning (EMSI)
 MLP (tabulaire) · CNN-like (images) · Traduction par récupération (séquences)
--------------------------------------------------------------------------------
 Réalisé par : Maryam Farhoune    |    Encadré par : Pr. HIDILA Zineb
 4e année Génie Informatique et Réseaux — option IAD — EMSI 2025/2026
--------------------------------------------------------------------------------
 100% NumPy / pandas / matplotlib : AUCUNE dépendance à PyTorch.
 Lancement :
     python -m pip install streamlit numpy pandas matplotlib
     streamlit run app.py
 Placez à côté de app.py les fichiers (ou les .zip) :
     data.csv  ·  mnist_train.csv / mnist_test.csv  ·  eng_-french.csv
================================================================================
"""
import os, re, glob, zipfile
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st

VIO = "#7A2E63"
st.set_page_config(page_title="Deep Learning — EMSI", page_icon="🧠", layout="wide")

# ----------------------------- Style ----------------------------------------
st.markdown(f"""
<style>
.block-container {{padding-top: 1.6rem;}}
h1, h2, h3 {{color: {VIO};}}
.stTabs [data-baseweb="tab-list"] {{gap: 6px;}}
.stTabs [data-baseweb="tab"] {{font-weight:600;}}
div[data-testid="stMetricValue"] {{color:{VIO};}}
.bigtitle {{font-size:2.0rem;font-weight:800;color:{VIO};margin-bottom:0;}}
.subtitle {{color:#555;margin-top:0;}}
</style>
""", unsafe_allow_html=True)

# ----------------------- Localisation des données ---------------------------
def _ensure_data():
    """Extrait les .zip présents puis renvoie les chemins des CSV trouvés."""
    if not glob.glob("**/data.csv", recursive=True) or \
       not glob.glob("**/mnist_train.csv", recursive=True) or \
       not glob.glob("**/eng_-french.csv", recursive=True):
        for z in glob.glob("*.zip"):
            try:
                with zipfile.ZipFile(z) as zf:
                    zf.extractall("datasets")
            except zipfile.BadZipFile:
                pass
    def find(name):
        f = glob.glob(f"**/{name}", recursive=True)
        return f[0] if f else None
    return find("data.csv"), find("mnist_train.csv"), find("mnist_test.csv"), find("eng_-french.csv")

BC, MTR, MTE, FRA = _ensure_data()

# ----------------------------- Fonctions ML (NumPy) -------------------------
relu = lambda z: np.maximum(0, z)
dre = lambda z: (z > 0).astype(float)
sig = lambda z: 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)

@st.cache_resource(show_spinner="Entraînement du MLP (Breast Cancer)…")
def train_breast_cancer(path):
    df = pd.read_csv(path)
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")].dropna(axis=1, how="all")
    if "id" in df.columns: df = df.drop(columns="id")
    feats = [c for c in df.columns if c != "diagnosis"]
    y = df["diagnosis"].map({"M": 1, "B": 0}).values.astype(int)
    X = df[feats].values.astype(float)
    rng = np.random.default_rng(0); idx = rng.permutation(len(X))
    cut = int(0.8 * len(X)); tr, te = idx[:cut], idx[cut:]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    Xtr, Xte = (X[tr]-mu)/sd, (X[te]-mu)/sd
    s = [Xtr.shape[1], 32, 16, 1]
    W = [rng.uniform(-np.sqrt(6/(a+b)), np.sqrt(6/(a+b)), (a, b)) for a, b in zip(s, s[1:])]
    B = [np.zeros((1, b)) for b in s[1:]]
    ytr = y[tr]
    for _ in range(400):
        a = [Xtr]; zs = []
        for i in range(len(W)-1):
            zz = a[-1]@W[i]+B[i]; zs.append(zz); a.append(relu(zz))
        zz = a[-1]@W[-1]+B[-1]; zs.append(zz); p = sig(zz)
        dz = (p - ytr.reshape(-1, 1)) / len(ytr)
        g = [a[-1].T@dz]; db = [dz.sum(0, keepdims=True)]; da = dz@W[-1].T
        for i in range(len(W)-2, -1, -1):
            dz = da*dre(zs[i]); g.insert(0, a[i].T@dz); db.insert(0, dz.sum(0, keepdims=True)); da = dz@W[i].T
        for i in range(len(W)): W[i] -= 0.08*g[i]; B[i] -= 0.08*db[i]
    def predict(Xz):
        a = Xz
        for i in range(len(W)-1): a = relu(a@W[i]+B[i])
        return sig(a@W[-1]+B[-1]).ravel()
    # métriques test
    pr = (predict(Xte) > 0.5).astype(int); yt = y[te]
    TP = int(((pr==1)&(yt==1)).sum()); TN = int(((pr==0)&(yt==0)).sum())
    FP = int(((pr==1)&(yt==0)).sum()); FN = int(((pr==0)&(yt==1)).sum())
    acc = (TP+TN)/len(yt); prec = TP/(TP+FP+1e-9); rec = TP/(TP+FN+1e-9); f1 = 2*prec*rec/(prec+rec+1e-9)
    # permutation importance
    base = (pr == yt).mean(); rng2 = np.random.default_rng(7); imp = []
    for j in range(Xte.shape[1]):
        d = []
        for _ in range(8):
            Xp = Xte.copy(); Xp[:, j] = rng2.permutation(Xp[:, j])
            d.append(base - ((predict(Xp) > 0.5).astype(int) == yt).mean())
        imp.append(np.mean(d))
    return dict(W=W, B=B, mu=mu, sd=sd, feats=feats, Xte=Xte, yte=yt,
                acc=acc, prec=prec, rec=rec, f1=f1, cm=(TN, FP, FN, TP),
                imp=np.array(imp))

@st.cache_resource(show_spinner="Entraînement du classifieur d'images (MNIST)…")
def train_mnist(mtr, mte):
    tr = pd.read_csv(mtr, nrows=20000); te = pd.read_csv(mte)
    Xm = tr.iloc[:, 1:].values.astype(np.float32)/255.; ym = tr.iloc[:, 0].values.astype(int)
    Xt = te.iloc[:, 1:].values.astype(np.float32)/255.; yt = te.iloc[:, 0].values.astype(int)
    def oh(y, k=10): o = np.zeros((len(y), k)); o[np.arange(len(y)), y] = 1; return o
    r = np.random.default_rng(1)
    W1 = r.normal(0, .05, (784, 128)); b1 = np.zeros((1, 128))
    W2 = r.normal(0, .05, (128, 10)); b2 = np.zeros((1, 10))
    Y = oh(ym); bs = 256
    for _ in range(10):
        idx = r.permutation(len(Xm))
        for k in range(0, len(Xm), bs):
            bi = idx[k:k+bs]; xb = Xm[bi]; yb = Y[bi]
            z1 = xb@W1+b1; h = relu(z1); p = softmax(h@W2+b2); m = len(bi)
            dz2 = (p-yb)/m; dW2 = h.T@dz2; db2 = dz2.sum(0, keepdims=True)
            dh = (dz2@W2.T)*dre(z1); dW1 = xb.T@dh; db1 = dh.sum(0, keepdims=True)
            W2 -= .3*dW2; b2 -= .3*db2; W1 -= .3*dW1; b1 -= .3*db1
    def proba(X): return softmax(relu(X@W1+b1)@W2+b2)
    acc = (proba(Xt).argmax(1) == yt).mean()
    return dict(W1=W1, b1=b1, W2=W2, b2=b2, Xt=Xt, yt=yt, acc=acc, proba=proba)

@st.cache_resource(show_spinner="Indexation du corpus de traduction…")
def build_translator(fra, n=8000, vocab_size=2000):
    fr = pd.read_csv(fra).iloc[:, :2]; fr.columns = ["en", "fr"]
    fr = fr.head(n).reset_index(drop=True)
    norm = lambda s: re.sub(r"[^a-z ]", " ", str(s).lower())
    en = [norm(s) for s in fr.en]
    cnt = Counter(w for s in en for w in s.split())
    vocab = {w: i for i, (w, _) in enumerate(cnt.most_common(vocab_size))}
    def vec(s):
        v = np.zeros(len(vocab), np.float32)
        for w in s.split():
            if w in vocab: v[vocab[w]] += 1
        nrm = np.linalg.norm(v); return v/nrm if nrm > 0 else v
    M = np.stack([vec(s) for s in en]).astype(np.float32)
    def translate(q):
        qv = vec(norm(q))
        if not qv.any(): return None
        sims = M@qv; i = int(sims.argmax())
        return dict(fr=fr.fr.iloc[i], en=fr.en.iloc[i], sim=float(sims[i]))
    return dict(translate=translate, pairs=fr)

# ------------------------------- En-tête ------------------------------------
st.markdown('<p class="bigtitle">🧠 Démonstrateur Deep Learning — EMSI</p>', unsafe_allow_html=True)
st.markdown('<p class="subtitle">MLP (tabulaire) · Images (MNIST) · Traduction (séquences) — '
            'Réalisé par <b>Maryam Farhoune</b>, encadré par <b>Pr. HIDILA Zineb</b> · '
            '4ᵉ année Génie Informatique et Réseaux (IAD)</p>', unsafe_allow_html=True)

if not (BC and MTR and MTE and FRA):
    st.error("Données introuvables. Placez à côté de `app.py` les fichiers "
             "`data.csv`, `mnist_train.csv`, `mnist_test.csv`, `eng_-french.csv` "
             "(ou les archives .zip correspondantes) puis rechargez la page.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs(["🩺 Tabulaire (Breast Cancer)",
                                  "🔢 Images (MNIST)",
                                  "🌍 Traduction (EN→FR)",
                                  "ℹ️ À propos"])

# ------------------------------- TAB 1 --------------------------------------
with tab1:
    m = train_breast_cancer(BC)
    st.subheader("Classification de tumeurs — Perceptron multicouche (MLP)")
    c = st.columns(4)
    c[0].metric("Accuracy", f"{m['acc']:.3f}")
    c[1].metric("Precision", f"{m['prec']:.3f}")
    c[2].metric("Recall", f"{m['rec']:.3f}")
    c[3].metric("F1-score", f"{m['f1']:.3f}")
    left, right = st.columns([1, 1])
    with left:
        st.markdown("**Prédiction sur un cas du jeu de test**")
        i = st.slider("Patient (jeu de test)", 0, len(m["Xte"])-1, 0)
        a = m["Xte"][i:i+1]
        for k in range(len(m["W"])-1): a = relu(a@m["W"][k]+m["B"][k])
        p = float(sig(a@m["W"][-1]+m["B"][-1]).ravel()[0])
        pred = "🔴 MALIN" if p > 0.5 else "🟢 BÉNIN"
        truth = "malin" if m["yte"][i] == 1 else "bénin"
        st.markdown(f"### {pred}")
        st.write(f"Probabilité de malignité : **{p*100:.1f}%** — vérité : *{truth}*")
        st.progress(p)
    with right:
        st.markdown("**Explicabilité (XAI) — importance des variables**")
        order = np.argsort(m["imp"])[::-1][:12]
        fig, ax = plt.subplots(figsize=(5.5, 4.2))
        ax.barh([m["feats"][j] for j in order][::-1], [m["imp"][j] for j in order][::-1], color=VIO)
        ax.set_xlabel("chute d'accuracy si la variable est permutée")
        fig.tight_layout(); st.pyplot(fig)
    TN, FP, FN, TP = m["cm"]
    st.caption(f"Matrice de confusion (test) — VN={TN}, FP={FP}, FN={FN}, VP={TP}")

# ------------------------------- TAB 2 --------------------------------------
with tab2:
    mn = train_mnist(MTR, MTE)
    st.subheader("Reconnaissance de chiffres manuscrits — MNIST")
    st.metric("Accuracy (test, 10 000 images)", f"{mn['acc']:.3f}")
    i = st.slider("Image du jeu de test", 0, len(mn["Xt"])-1, 0, key="mnist")
    proba = mn["proba"](mn["Xt"][i:i+1])[0]
    pred = int(proba.argmax())
    cc = st.columns([1, 2])
    with cc[0]:
        fig, ax = plt.subplots(figsize=(2.6, 2.6))
        ax.imshow(mn["Xt"][i].reshape(28, 28), cmap="gray"); ax.axis("off")
        ax.set_title(f"Prédit : {pred}  (vrai : {mn['yt'][i]})", color=VIO, fontsize=11)
        st.pyplot(fig)
    with cc[1]:
        fig, ax = plt.subplots(figsize=(5.5, 2.6))
        ax.bar(range(10), proba, color=VIO); ax.set_xticks(range(10))
        ax.set_xlabel("chiffre"); ax.set_ylabel("probabilité"); ax.set_ylim(0, 1)
        fig.tight_layout(); st.pyplot(fig)
    st.markdown("**Quelques prédictions sur le jeu de test**")
    rng = np.random.default_rng(0); sample = rng.choice(len(mn["Xt"]), 10, replace=False)
    pp = mn["proba"](mn["Xt"][sample]).argmax(1)
    fig, axes = plt.subplots(2, 5, figsize=(10, 4))
    for ax, s, pr in zip(axes.ravel(), sample, pp):
        ax.imshow(mn["Xt"][s].reshape(28, 28), cmap="gray"); ax.axis("off")
        ok = pr == mn["yt"][s]
        ax.set_title(f"{pr}", color=("green" if ok else "red"))
    fig.tight_layout(); st.pyplot(fig)

# ------------------------------- TAB 3 --------------------------------------
with tab3:
    tr = build_translator(FRA)
    st.subheader("Traduction anglais → français (par récupération)")
    st.caption("Modèle de séquences léger : la phrase saisie est comparée au corpus "
               "(similarité cosinus sur sac-de-mots) et la traduction de la phrase la plus proche est renvoyée.")
    q = st.text_input("Phrase en anglais", "I am very happy")
    if q.strip():
        r = tr["translate"](q)
        if r is None:
            st.warning("Aucun mot reconnu dans le corpus. Essayez une phrase plus simple.")
        else:
            st.markdown(f"### 🇫🇷 {r['fr']}")
            st.write(f"Phrase la plus proche du corpus : *« {r['en'].strip()} »*  "
                     f"(similarité = {r['sim']:.2f})")
    st.markdown("**Exemples de paires du corpus**")
    st.dataframe(tr["pairs"].head(8), use_container_width=True)

# ------------------------------- TAB 4 --------------------------------------
with tab4:
    st.subheader("À propos du projet")
    st.markdown("""
Cette interface accompagne le **projet de fin de module Deep Learning** de l'EMSI. Elle illustre
de façon interactive les trois familles d'architectures étudiées, sur les **vrais jeux de données** :

- **Tabulaire — Breast Cancer Wisconsin** : un MLP classe les tumeurs (bénin/malin) avec une
  explication par *permutation importance* (Explainable AI).
- **Images — MNIST** : un réseau de neurones reconnaît les chiffres manuscrits et affiche la
  distribution de probabilité.
- **Séquences — corpus anglais/français** : traduction par récupération (similarité de phrases).

Le **notebook** `Projet_DL_EMSI.ipynb` contient l'étude complète (MLP, CNN/LeNet, RNN/LSTM/GRU,
Seq2Seq) ainsi que les extensions (modèles hybrides, ensemble learning, ablation, XAI).
Cette application est volontairement **100 % NumPy** (sans PyTorch) pour un lancement immédiat.

*Réalisé par Maryam Farhoune — Encadré par Pr. HIDILA Zineb — EMSI 2025/2026.*
""")
