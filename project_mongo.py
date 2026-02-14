# project_mongo.py
# ETL: connecta a MongoDB, neteja, calcula features i guarda CSVs per als següents passos.

from pymongo import MongoClient
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler

# Connexió MongoDB
client = MongoClient("mongodb://localhost:27017")
db = client["feb_db"]
collection = db["FEB3_players_statistics"]

#  Carregar i filtrar dades 

query = {
    "season_id": "2023-2024",
    "competition_feb_id": "111",
    "minutes": {"$gt": 0}
}

data = list(collection.find(query))
df = pd.DataFrame(data)
print("Dades carregades. Shape:", df.shape)


df = df.loc[:, ~df.columns.duplicated()]


if 'rc_mbr_a' in df.columns:
    mode_val = df['rc_mbr_a'].mode()
    if not mode_val.empty:
        df['rc_mbr_a'] = df['rc_mbr_a'].fillna(mode_val.iloc[0])

#   Selecció de columnes numèriques d'interès 
desired_num_cols = [
    "pts","ast","trb","minutes",
    "2pm","2pa","3pm","3pa",
    "fga","fta","orb","tov",
    "rc_c3r_m","rc_c3r_a","rc_ce3l_m","rc_ce3l_a",
    "rc_mbl_m","rc_mbr_m","rc_pr_m","rc_pc_m","rc_pl_m",
    "rc_c3l_m","rc_e3l_m","rc_e3r_m"
]

num_cols = [c for c in desired_num_cols if c in df.columns]

#  Agrupar per jugador (mitjanes per partit) 

df_grouped = df.groupby("player_feb_id", as_index=False)[num_cols].mean()
print("Agrupat per jugador. Shape df_grouped:", df_grouped.shape)

#  Filtrar jugadors amb poca mostra (mínim 5 partits) 
partidos_por_jugador = df.groupby("player_feb_id").size()
jugadores_validos = partidos_por_jugador[partidos_por_jugador >= 5].index
df_grouped = df_grouped[df_grouped["player_feb_id"].isin(jugadores_validos)].reset_index(drop=True)
print("Jugadors amb >=5 partits. Shape df_grouped:", df_grouped.shape)

#  Crear noves estadístiques 

# Possessions
df_grouped["possessions"] = df_grouped.get("fga", 0) + 0.44 * df_grouped.get("fta", 0) - df_grouped.get("orb", 0) + df_grouped.get("tov", 0)

# OER (evitant divisió per zero)
df_grouped["OER"] = df_grouped["pts"] / df_grouped["possessions"].replace(0, np.nan)
df_grouped["OER"] = df_grouped["OER"].fillna(0)

# DER (Defensive Efficiency Rating) 
df_grouped["DER"] = (df_grouped.get("stl", 0) + df_grouped.get("blk", 0) + df_grouped.get("drb", 0)) / df_grouped["possessions"].replace(0, np.nan)
df_grouped["DER"] = df_grouped["DER"].fillna(0)

# Ús de tirs 2 i 3 
fga_safe = df_grouped["fga"].replace(0, np.nan)
df_grouped["uso_2p"] = (df_grouped.get("2pa", 0) / fga_safe).fillna(0)
df_grouped["uso_3p"] = (df_grouped.get("3pa", 0) / fga_safe).fillna(0)

# Eficàcia per zona 
df_grouped["eficacia_C3R"] = df_grouped.get("rc_c3r_m", 0) / df_grouped.get("rc_c3r_a", 1).replace(0, np.nan)
df_grouped["eficacia_C3R"] = df_grouped["eficacia_C3R"].fillna(0)

df_grouped["eficacia_Ce3L"] = df_grouped.get("rc_ce3l_m", 0) / df_grouped.get("rc_ce3l_a", 1).replace(0, np.nan)
df_grouped["eficacia_Ce3L"] = df_grouped["eficacia_Ce3L"].fillna(0)

# Interiors vs exteriors (sumes per jugador)
interiores_cols = [c for c in ["rc_mbl_m","rc_mbr_m","rc_pr_m","rc_pc_m","rc_pl_m"] if c in df_grouped.columns]
exteriores_cols = [c for c in ["rc_c3l_m","rc_c3r_m","rc_e3l_m","rc_e3r_m"] if c in df_grouped.columns]

df_grouped["interiores"] = df_grouped[interiores_cols].sum(axis=1) if interiores_cols else 0
df_grouped["exteriores"] = df_grouped[exteriores_cols].sum(axis=1) if exteriores_cols else 0

den = (df_grouped["interiores"] + df_grouped["exteriores"]).replace(0, np.nan)
df_grouped["pct_interiores"] = (df_grouped["interiores"] / den).fillna(0)
df_grouped["pct_exteriores"] = (df_grouped["exteriores"] / den).fillna(0)

#  Dataset final per clustering (features escollides) 
features_finales = [
    "pts","ast","trb",
    "OER","uso_2p","uso_3p",
    "pct_interiores","pct_exteriores","DER"
]
# Comprovar 
features_present = [f for f in features_finales if f in df_grouped.columns]
dataset_final = df_grouped[["player_feb_id"] + features_present].set_index("player_feb_id").copy()

dataset_final = dataset_final.fillna(0)

#  Escalar 
scaler = MinMaxScaler()
X_scaled_preview = scaler.fit_transform(dataset_final)

#  fitxers per a model i visualització 
dataset_final.to_csv("dataset_final.csv", index_label="player_feb_id")
df_grouped.to_csv("df_grouped.csv", index_label="player_feb_id")

print("ETL complet. Arxius guardats: dataset_final.csv, df_grouped.csv")


# Justificació de les variables:
# pts, ast, trb: punts, assistències i rebots, mesures bàsiques del rendiment
# OER: mesura l’eficiència ofensiva
# uso_2p, uso_3p: indica tendència de tir de 2 o 3 punts
# pct_interiores, pct_exteriores: distribució de tirs segons la posició a la pista
