# visualitzacio.py
# Genera gràfics a partir de dataset_final_clusters.csv i df_grouped.csv

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import MinMaxScaler

# Carregar dades 
dataset_final = pd.read_csv("dataset_final_clusters.csv", index_col=0)
df_grouped = pd.read_csv("df_grouped.csv", index_col=0)
print("Dades carregades per visualització. Jugadors:", dataset_final.shape[0])

# Preparar X_scaled per a t-SNE (sense la columna cluster) 
features = [c for c in dataset_final.columns if c != "cluster"]
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(dataset_final[features])
kmeans_labels = dataset_final["cluster"].values

#   Gràfics bàsics 
plt.figure()
sns.histplot(dataset_final["pts"], bins=30)
plt.title("Distribució de punts per jugador")
plt.xlabel("pts")
plt.show()

plt.figure()
sns.scatterplot(data=dataset_final, x="pts", y="ast")
plt.title("Punts vs Assistències")
plt.show()

# Mitjanes per cluster (bar plot)
plt.figure(figsize=(10,4))
dataset_final.groupby("cluster").mean().plot(kind="bar")
plt.title("Mitjanes estadístiques per clúster")
plt.tight_layout()
plt.show()



#   visualitzar clusters en 2D 
tsne = TSNE(n_components=2, random_state=42, perplexity=30, init="pca")
X_tsne = tsne.fit_transform(X_scaled)

plt.figure(figsize=(6,5))
plt.scatter(X_tsne[:,0], X_tsne[:,1], c=kmeans_labels, cmap="tab10", s=10)
plt.title("t-SNE: visualització dels clústers")
plt.xlabel("TSNE-1"); plt.ylabel("TSNE-2")
plt.show()

#   Heatmap zones de tir (mitjana global) 
zonas_cols = [c for c in ["rc_mbl_m","rc_mbr_m","rc_c3r_m","rc_c3l_m"] if c in df_grouped.columns]
if zonas_cols:
    zonas = df_grouped[zonas_cols].mean()
    plt.figure(figsize=(4,3))
    sns.heatmap(zonas.to_frame(), annot=True, fmt=".2f")
    plt.title("Zones de tir més utilitzades (mitjana)")
    plt.show()
else:
    print("No hi ha columnes de zones de tir a df_grouped per fer heatmap.")

#   Zones per cluster 
if "cluster" in dataset_final.columns:
    merged = df_grouped.merge(dataset_final["cluster"], left_index=True, right_index=True, how="inner")
    zonas_por_cluster = merged.groupby("cluster")[[c for c in zonas_cols if c in merged.columns]].mean()
    print("Zones per cluster (mitjanes):")
    print(zonas_por_cluster)
else:
    print("No s'ha trobat la columna 'cluster' a dataset_final.")
