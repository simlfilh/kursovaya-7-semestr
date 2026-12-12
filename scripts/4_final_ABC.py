# -*- coding: utf-8 -*-
"""Финальный вариант: A / B / C

Конвертировано из ноутбука «module 1/foods clustering/4.ipynb».
Проект: «Курсовая», 7 семестр (СПбГЭУ) — система подбора рациона.

Модуль 1. Три варианта признаков (A: граммы+доли, B: доли, C: граммы), сравнение пар по ARI/MI/NMI, PCA и ternary графики. Сохраняет foods_clustered_ABC.csv, cluster_comparison_summary.csv, cluster_k_scores.csv — их использует модуль 3.

Запуск:
    python "scripts/4_final_ABC.py"

Скрипт читает данные из папки data в корне проекта.
"""
import os
from pathlib import Path

os.chdir(Path(__file__).resolve().parents[1])


# Кластеризация продуктов по нутриентам
# - Вариант A: log(граммы) + доли калорий из БЖУ
# - Вариант B: только доли калорий из БЖУ
# - Вариант C: только граммы (baseline)
#
# Сравнение структур: ARI, MI, NMI + кросс-таблицы


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score, davies_bouldin_score,
    adjusted_rand_score,
    mutual_info_score,
    normalized_mutual_info_score,
)
from sklearn.decomposition import PCA


RANDOM_STATE = 42
K_RANGE = range(2, 11)
K_FINAL = 5


df = pd.read_csv("data/foods.csv")


num_cols = ["kcal", "protein", "fat", "carbs"]
df[num_cols] = (
    df[num_cols]
    .apply(pd.to_numeric, errors="coerce")
    .fillna(0.0)          # в датасете соль с пустыми БЖУ
    .clip(lower=0)
)


# 1. Доли калорий из макронутриентов


kcal_safe = df["kcal"].replace(0, np.nan)


df["protein_kcal_share"] = df["protein"] * 4 / kcal_safe
df["fat_kcal_share"]     = df["fat"]     * 9 / kcal_safe
df["carb_kcal_share"]    = df["carbs"]   * 4 / kcal_safe


share_cols = ["protein_kcal_share", "fat_kcal_share", "carb_kcal_share"]


# kcal = 0 (соль) → NaN → 0
df[share_cols] = df[share_cols].fillna(0.0)

# Обрезаем выбросы (>1 бывает из-за округлений в USDA)
df[share_cols] = df[share_cols].clip(0, 1)

# Перенормировка: сумма долей = 1
row_sum = df[share_cols].sum(axis=1).replace(0, np.nan)
df[share_cols] = df[share_cols].div(row_sum, axis=0).fillna(0.0)


print("\nДоли калорий из БЖУ — describe:")
df[share_cols].describe().round(3)


print("Макс. отклонение суммы долей от 1:",
      (df[share_cols].sum(axis=1) - 1).abs().max().round(4))


# 2. Логарифмированные абсолютные признаки


df["log_kcal"]    = np.log1p(df["kcal"])
df["log_protein"] = np.log1p(df["protein"])
df["log_fat"]     = np.log1p(df["fat"])
df["log_carbs"]   = np.log1p(df["carbs"])
abs_cols = ["log_kcal", "log_protein", "log_fat", "log_carbs"]


# 3. Утилиты


def pick_k(X_scaled, k_range=K_RANGE):
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=20)
        lbl = km.fit_predict(X_scaled)
        rows.append({
            "k": k,
            "silhouette":     silhouette_score(X_scaled, lbl),
            "davies_bouldin": davies_bouldin_score(X_scaled, lbl),
            "inertia":        km.inertia_,
        })
    return pd.DataFrame(rows).round(4)


def cluster_and_report(df, X_scaled, k, tag):
    km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=50)
    labels = km.fit_predict(X_scaled)
    df[f"cluster_{tag}"] = labels

    profile = df.groupby(f"cluster_{tag}")[share_cols + num_cols].mean().round(3)
    profile["n"] = df.groupby(f"cluster_{tag}").size()
    print(f"\n[{tag}] Профили кластеров (k={k}):\n", profile)

    ct = pd.crosstab(df[f"cluster_{tag}"], df["category"])
    print(f"\n[{tag}] Top-3 категории по кластерам:")
    for c in ct.index:
        top = ct.loc[c].sort_values(ascending=False).head(3)
        print(f"  cluster {c}: " + ", ".join(f"{cat} ({v})" for cat, v in top.items()))

    print(f"\n[{tag}] Примеры продуктов:")
    for c in sorted(df[f"cluster_{tag}"].unique()):
        sample = df.loc[df[f"cluster_{tag}"] == c, "name"].head(6).tolist()
        print(f"  cluster {c}: {sample}")
    return labels


def plot_pca(X_scaled, labels, tag, fname):
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    Z = pca.fit_transform(X_scaled)
    plt.figure(figsize=(9, 6))
    sc = plt.scatter(Z[:, 0], Z[:, 1], c=labels, cmap="tab10", s=25,
                     edgecolor="k", linewidths=0.2)
    plt.xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    plt.ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    plt.title(f"Кластеры — Вариант {tag}")
    plt.colorbar(sc, label="cluster")
    plt.tight_layout()
    plt.savefig(Path("reports/figures") / fname, dpi=150)
    plt.show()


def compare_partitions(df, col_a, col_b, tag_a, tag_b):
    la, lb = df[col_a], df[col_b]
    ari = adjusted_rand_score(la, lb)
    mi  = mutual_info_score(la, lb)
    nmi = normalized_mutual_info_score(la, lb)

    print(f"\n--- Сравнение {tag_a} vs {tag_b} ---")
    print(f"Adjusted Rand Index:      {ari:.4f}")
    print(f"Mutual Information (raw): {mi:.4f}")
    print(f"Normalized Mutual Info:   {nmi:.4f}")

    ct = pd.crosstab(la, lb, margins=True)
    print(f"\nКросс-таблица {col_a} × {col_b}:\n{ct}")

    ct_inner = pd.crosstab(la, lb)
    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(ct_inner.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(ct_inner.shape[1]))
    ax.set_xticklabels(ct_inner.columns)
    ax.set_yticks(range(ct_inner.shape[0]))
    ax.set_yticklabels(ct_inner.index)
    ax.set_xlabel(f"cluster_{tag_b}")
    ax.set_ylabel(f"cluster_{tag_a}")
    ax.set_title(f"{tag_a} × {tag_b}: ARI={ari:.3f}, MI={mi:.3f}, NMI={nmi:.3f}")
    for i in range(ct_inner.shape[0]):
        for j in range(ct_inner.shape[1]):
            v = ct_inner.values[i, j]
            if v > 0:
                ax.text(j, i, v, ha="center", va="center",
                        color="white" if v > ct_inner.values.max()/2 else "black",
                        fontsize=9)
    plt.colorbar(im, ax=ax, label="n продуктов")
    plt.tight_layout()
    plt.savefig(f"reports/figures/crosstab_{tag_a}_{tag_b}.png", dpi=150)
    plt.show()

    return {"pair": f"{tag_a} vs {tag_b}",
            "ARI": round(ari, 4),
            "MI":  round(mi, 4),
            "NMI": round(nmi, 4)}


# 4. ВАРИАНТ A: граммы (log) + доли


pre_A = ColumnTransformer([
    ("abs",   RobustScaler(),   abs_cols),
    ("share", StandardScaler(), share_cols),
])
X_A = pre_A.fit_transform(df)


print("ВАРИАНТ A: log(граммы) + доли")
scores_A = pick_k(X_A)
scores_A


labels_A = cluster_and_report(df, X_A, K_FINAL, "A")
plot_pca(X_A, labels_A, "A", "clusters_A_pca.png")


# 5. ВАРИАНТ B: только доли


X_B = StandardScaler().fit_transform(df[share_cols])


print("ВАРИАНТ B: только доли калорий из БЖУ")
scores_B = pick_k(X_B)
scores_B


labels_B = cluster_and_report(df, X_B, K_FINAL, "B")
plot_pca(X_B, labels_B, "B", "clusters_B_pca.png")


# 6. ВАРИАНТ C: только граммы (baseline)


X_C = RobustScaler().fit_transform(df[abs_cols])


print("ВАРИАНТ C: только граммы (log)")
scores_C = pick_k(X_C)
scores_C


labels_C = cluster_and_report(df, X_C, K_FINAL, "C")
plot_pca(X_C, labels_C, "C", "clusters_C_pca.png")


# 7. СРАВНЕНИЯ ПАР РАЗБИЕНИЙ


comparisons = []

# Главное: меняют ли доли структуру «чистых граммов»
comparisons.append(compare_partitions(df, "cluster_C", "cluster_A", "C", "A"))

# Насколько граммы дополняют доли
comparisons.append(compare_partitions(df, "cluster_B", "cluster_A", "B", "A"))

# Доли vs граммы напрямую
comparisons.append(compare_partitions(df, "cluster_B", "cluster_C", "B", "C"))


print("СРАВНЕНИЯ ПАР")
summary = pd.DataFrame(comparisons)
print("\nСводка метрик:\n", summary.to_string(index=False))


# 8. ДИАГНОСТИКА: что «потерял» каждый вариант


print("\nСредние kcal по (cluster_C, cluster_A):")
df.groupby(["cluster_C", "cluster_A"])["kcal"].mean().round(1).unstack().fillna(0)


print("\nСредние kcal по (cluster_C, cluster_B):")
df.groupby(["cluster_C", "cluster_B"])["kcal"].mean().round(1).unstack().fillna(0)


print("\nStd(kcal) внутри кластеров — чем больше, тем хуже признак описывает энергию:")
pd.concat([
    df.groupby("cluster_C")["kcal"].std().rename("C: только граммы"),
    df.groupby("cluster_B")["kcal"].std().rename("B: только доли"),
    df.groupby("cluster_A")["kcal"].std().rename("A: граммы+доли"),
], axis=1).round(1)


# 9. Ternary plot (опционально)


import ternary


for tag, labels in [("A", labels_A), ("B", labels_B)]:
    fig, tax = ternary.figure(scale=100)
    tax.boundary(linewidth=1.0)
    tax.gridlines(color="gray", multiple=10)
    tax.scatter(df[share_cols].values * 100,
                c=labels, cmap="tab10", s=25,
                edgecolor="k", linewidths=0.2)
    tax.set_title(f"Кластеры {tag} по долям калорий Б/Ж/У")
    tax.left_axis_label("Fat %", fontsize=9)
    tax.right_axis_label("Carbs %", fontsize=9)
    tax.bottom_axis_label("Protein %", fontsize=9)
    tax.ticks(axis="lbr", linewidth=1, multiple=20, fontsize=8)
    plt.savefig(f"reports/figures/clusters_{tag}_ternary.png", dpi=150)
    tax.clear_matplotlib_ticks()
    tax.show()


out_cols = (
    ["fdc_id", "name", "category",
     "cluster_A", "cluster_B", "cluster_C"]
    + num_cols + share_cols
)
df[out_cols].to_csv("data/foods_clustered_ABC.csv", index=False)
summary.to_csv("data/cluster_comparison_summary.csv", index=False)


print(pd.concat([scores_A.assign(variant="A"),
           scores_B.assign(variant="B"),
           scores_C.assign(variant="C")]) \
  .to_csv("data/cluster_k_scores.csv", index=False))


print("\nСохранено:")
print("  foods_clustered_ABC.csv         — продукты + кластеры A/B/C")
print("  cluster_comparison_summary.csv  — ARI / MI / NMI по парам")
print("  cluster_k_scores.csv            — метрики подбора k для A/B/C")
print("  clusters_{A,B,C}_pca.png        — PCA-графики")
print("  crosstab_C_A.png, crosstab_B_A.png, crosstab_B_C.png — heatmap сравнений")
print("  clusters_{A,B}_ternary.png      — если установлен python-ternary")
