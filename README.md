# Projet de fin de module — Deep Learning (EMSI)

**Conception, implémentation, comparaison et analyse critique de modèles de deep learning pour données tabulaires, images et séquences.**

- **Réalisé par :** Maryam Farhoune
- **Encadré par :** Pr. HIDILA Zineb
- **Filière :** 4ᵉ année Génie Informatique et Réseaux — option IAD (Intelligence Artificielle & Data)
- **Établissement :** EMSI Casablanca — Année universitaire 2025/2026

---

## 🎯 Objectif

Montrer comment **l'architecture d'un réseau doit s'adapter à la structure des données**, à travers trois familles de modèles appliquées à trois jeux de données réels, puis des **extensions avancées**.

| Partie | Modèles | Données | Dataset |
|--------|---------|---------|---------|
| I | **MLP** | tabulaires | Breast Cancer Wisconsin |
| II | **CNN** (LeNet) | images | MNIST |
| III | **RNN / LSTM / GRU / Seq2Seq** | séquences | Corpus parallèle anglais–français |
| IV | **Extensions** | — | Modèles hybrides (CNN+RNN/LSTM), Ensemble learning, Étude d'ablation, Explainable AI (XAI) |

## 📊 Principaux résultats

| Modèle | Donnée | Métrique | Résultat |
|--------|--------|----------|----------|
| MLP | Breast Cancer | Accuracy / F1 | 0,974 / 0,968 |
| CNN (LeNet) | MNIST | Accuracy test | 98,1 % |
| RNN (avec / sans gradient clipping) | EN–FR | Perplexité | 8,24 / 16,09 |
| Ensemble de 7 MLP | Breast Cancer | Accuracy | 0,974 |
| Ablation (sans standardisation) | Breast Cancer | Accuracy | 0,664 |

## 🗂️ Structure du dépôt

```
.
├── Projet_DL_EMSI.ipynb          # Notebook complet (3 parties + extensions), exécutable sur Colab
├── Rapport_Projet_DL_EMSI.docx   # Rapport scientifique
├── Rapport_Projet_DL_EMSI.pdf    # Version PDF du rapport
├── app.py                        # Interface Streamlit (démo MLP + XAI)
├── requirements.txt
├── code_experiences/             # Scripts NumPy des expériences de référence
├── figures/                      # Figures générées
└── README.md
```

## 🚀 Exécution

### Option A — Google Colab (recommandé)
1. Ouvrir `Projet_DL_EMSI.ipynb` dans Google Colab.
2. Exécuter la cellule **« Datasets »** (montage Google Drive + dépôt unique des 3 archives `.zip`).
3. *Exécution → Tout exécuter* (un GPU T4 accélère les Parties II et III).

### Option B — Local
```bash
pip install -r requirements.txt
jupyter notebook Projet_DL_EMSI.ipynb
```

### Interface de démonstration (Streamlit)
```bash
pip install -r requirements.txt
streamlit run app.py
```

## 📚 Datasets

- **Breast Cancer Wisconsin** — `data.csv` (569 × 30, classe `diagnosis` M/B).
- **MNIST** — `mnist_train.csv` / `mnist_test.csv` (60 000 / 10 000 images 28×28).
- **Corpus EN–FR** — `eng_-french.csv` (paires de phrases anglais/français).

> Les fichiers de données ne sont pas versionnés (voir `.gitignore`) : ils sont chargés à l'exécution.

## 📝 Licence

Projet académique réalisé dans le cadre du module Deep Learning — EMSI.
