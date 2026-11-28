# happycity-gen

## Pilote de données — Guéliz / Park Harti (Marrakech)

Première carte 128 × 128 px (5 m/px, 640 m × 640 m, EPSG:32629) : 5 couches binaires, parcelles candidates
*hypothétiques*, réseau piéton métrique, origines résidentielles, entrées de parc, A400 initial.

**Relancer** (Python ≥ 3.11, connexion inutile : l'instantané OSM figé est dans `data/pilot/snapshot_osm/`) :

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python notebooks/run_notebook.py                # exécute notebooks/01_pilote_marrakech.ipynb de haut en bas
# ou : jupyter lab notebooks/01_pilote_marrakech.ipynb  (noyau « python3 »)
```

* Pour retélécharger OSM (plusieurs minutes, résultats différents) : mettre `REFRESH = True` dans la cellule de paramètres.
  Overpass est instable : le code réessaie automatiquement.
* Sorties dans `data/pilot/` : `carte_pilote.png`, `carte_pilote_5couches.tif/.npz`, `couches/*.npy`, `parcelles_candidates.*`,
  `reseau_pieton.graphml`, `origines_residentielles.gpkg`, `entrees_parcs.gpkg`, `a400_initial.json`, `couverture_annotations.csv`.
* Le notebook est généré par `notebooks/build_notebook.py` ; la logique réutilisable est dans `datagen/pilot.py`.
* Aucune donnée synthétique. Les parcelles sont **hypothétiques** (aucun cadastre) ; l'usage résidentiel est en grande partie **inféré**.
