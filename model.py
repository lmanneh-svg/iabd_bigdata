# model.py
# Agafa dataset_final.csv, busca k amb elbow+silhouette, calcula clusters i guarda dataset amb cluster.
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from kneed import KneeLocator
import matplotlib.pyplot as plt

#  Carregar dades preparades 
dataset_final = pd.read_csv("dataset_final.csv", index_col=0)
print("Dataset carregat. Shape:", dataset_final.shape)

#  Escalat(de nou  )
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(dataset_final)

#  Provar diferents k (Elbow + Silhouette) 
inertia = []
silhouette_scores = []
k_values = range(2, 11)

for k in k_values:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_scaled)
    inertia.append(km.inertia_)
    try:
        silhouette_scores.append(silhouette_score(X_scaled, km.labels_))
    except Exception:
        silhouette_scores.append(np.nan)

# Plots per inspecció 
plt.figure(figsize=(6,3))
plt.plot(k_values, inertia, marker='o')
plt.title("Elbow (Inertia)")
plt.xlabel("k")
plt.show()

plt.figure(figsize=(6,3))
plt.plot(k_values, silhouette_scores, marker='o')
plt.title("Silhouette score")
plt.xlabel("k")
plt.show()

#  Selecció automàtica de k  
kl = KneeLocator(list(k_values), inertia, curve="convex", direction="decreasing")
best_k = kl.elbow
if best_k is None:

    sil_array = np.array(silhouette_scores, dtype=np.float64)
    if np.all(np.isnan(sil_array)):
        best_k = 3 
    else:
        best_k = int(k_values[np.nanargmax(sil_array)])
print("k seleccionat:", best_k)

# Ajust final KMeans i guardar labels 
kmeans = KMeans(n_clusters=best_k, random_state=42, n_init=10)
dataset_final["cluster"] = kmeans.fit_predict(X_scaled)

# Guardar dataset amb cluster
dataset_final.to_csv("dataset_final_clusters.csv", index_label="player_feb_id")
print("Dataset amb clusters guardat a dataset_final_clusters.csv")

#  Crear resum per clúster (mitjanes) i guardar 

try:
    df_grouped = pd.read_csv("df_grouped.csv", index_col=0)
    df_grouped_with_cluster = df_grouped.merge(dataset_final["cluster"], left_index=True, right_index=True, how="inner")
    cluster_summary = df_grouped_with_cluster.groupby("cluster").mean()
    cluster_summary.to_csv("cluster_summary.csv")
    print("Resum per clúster guardat a cluster_summary.csv")
except FileNotFoundError:
    print("Avis: df_grouped.csv no trobat — no s'ha pogut generar cluster_summary.csv")

print("model.py complet.")


#  INTERPRETACIÓ DELS CLÚSTERS 
print("\n NOMS DELS CLÚSTERS ")

cluster_names = {
    0: "Roleplayers / Jugadors secundaris",
    1: "Estrelles ofensives / Anotadors principals",
    2: "Ala-pivots / Jugadors versàtils",
    3: "Especialistes defensius / Energètics",
    4: "Tiradors exteriors purs"
}

for i, name in cluster_names.items():
    print(f"Clúster {i}: {name}")

# Guardar amb detalls
with open("interpretacio_clusters.txt", "w", encoding="utf-8") as f:
    f.write("INTERPRETACIÓ DELS CLÚSTERS\n")
    f.write( "\n\n")
    
    f.write("Clúster 0: Roleplayers / Jugadors secundaris\n")
    f.write("  - Pts baixos (~5), ast baix, trb baix\n")
    f.write("  - Jugadors de banqueta amb pocs minuts\n\n")
    
    f.write("Clúster 1: Estrelles ofensives / Anotadors principals\n")
    f.write("  - Pts MÉS ALTS (~11-12), ast alt (~2.5), trb alt (~4.5)\n")
    f.write("  - Jugadors complets i referents de l'equip\n\n")
    
    f.write("Clúster 2: Ala-pivots / Jugadors versàtils\n")
    f.write("  - Pts mitjà-alt (~6.5), trb alt (~4.7)\n")
    f.write("  - Ús equilibrat de tirs interiors i exteriors\n\n")
    
    f.write("Clúster 3: Especialistes defensius / Energètics\n")
    f.write("  - Pts baixos (~3.5), trb baix (~1.8)\n")
    f.write("  - Jugadors enfocats en defensa i intensitat\n\n")
    
    f.write("Clúster 4: Tiradors exteriors purs\n")
    f.write("  - Pts mitjà (~4), ast baix, trb baix\n")
    f.write("  - Especialitzats en tirs de 3 punts\n\n")

print("Fitxer 'interpretacio_clusters.txt' creat amb èxit!")