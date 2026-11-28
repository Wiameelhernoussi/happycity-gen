"""Génère notebooks/01_pilote_marrakech.ipynb (python notebooks/build_notebook.py)."""
import nbformat as nbf
nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md("""
# HappyCity Gen — Pilote de données : quartier Guéliz / Park Harti (Marrakech)

**Objectif de ce notebook** : préparer et vérifier **une** carte de quartier 128 × 128 px (5 m/pixel, 640 m × 640 m)
avant tout entraînement : 5 couches binaires, parcelles candidates documentées, réseau piéton métrique,
origines résidentielles, entrées de parc, et un premier **A400**.

> ⚠️ Aucune donnée synthétique n'est utilisée dans ce notebook : tout provient d'OpenStreetMap.
> Les éléments *inférés* ou *hypothétiques* sont explicitement étiquetés comme tels.
> Les parcelles « candidates » **ne sont pas** des terrains réellement disponibles.
""")

md("## 0. Paramètres et imports")
code("""
import sys, os, json, datetime, warnings
warnings.filterwarnings("ignore")
ROOT = os.path.abspath(os.path.join(os.getcwd(), "..")) if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
sys.path.insert(0, os.path.join(ROOT, "datagen"))
import numpy as np, pandas as pd, geopandas as gpd, networkx as nx, osmnx as ox, rasterio
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from shapely.geometry import LineString, Point
from shapely.ops import unary_union
import pilot as P

OUT = os.path.join(ROOT, "data", "pilot"); SNAP = os.path.join(OUT, "snapshot_osm")
os.makedirs(OUT, exist_ok=True)
CENTRE = (31.6298, -8.0102)   # (lat, lon) : centroïde du Park Harti, Guéliz
REFRESH = False               # True = retélécharger OSM (plusieurs minutes, résultat non identique)
SEUIL_M = 400.0               # seuil de marche pour A400
np.random.seed(0)             # aucune part d'aléatoire ici, graine fixée par principe
print("osmnx", ox.__version__, "| racine :", ROOT)
""")

md("""
## 1. Choix de la zone pilote

Exploration OSM de Marrakech (Guéliz, Hivernage, Médina, Majorelle) : parcs publics, entrées étiquetées,
densité de bâtiments. **Park Harti** (≈ 7 ha, `leisure=park`, sans restriction d'accès dans OSM) a été retenu parce que :

* il a **2 entrées étiquetées `entrance=main`** sur son contour (une exploration plus large de Marrakech montrait que beaucoup
  de parcs n'en ont aucune : Majorelle 1 sortie, Cyber Parc 1, Place du 16 Novembre 0) ;
* il est entouré de bâtiments (tissu urbain de Guéliz) et d'un réseau de rues dense ;
* son voisinage est cartographié (réseau piéton, bâtiments, terrains de sport, etc.).

Limites de ce choix : comparaison **rapide** (nombre d'entrées par parc ; comptage détaillé des bâtiments fait seulement pour Park Harti,
l'extraction de Majorelle et du Cyber Parc ayant été interrompue par des erreurs réseau Overpass ; seul le Jardin Secret, en Médina, compte plus d'entrées mais il est petit (0,3 ha) et sans logements bien identifiés) ; l'usage des bâtiments est très mal renseigné (voir §2).
""")

md("""
## 2. Données OSM : téléchargement ou instantané figé

La fenêtre est un carré de 640 m aligné sur la grille de 5 m, en **EPSG:32629** (UTM 29N, mètres).
On télécharge aussi une **marge de 500 m** autour (réseau piéton, parcs, entrées) : un parc ou un chemin juste hors du carré
peut desservir un logement situé dedans.

Par défaut on relit l'**instantané figé** (`data/pilot/snapshot_osm/`) pour que les résultats soient reproductibles ;
`REFRESH = True` relance le téléchargement.
""")
code("""
WIN, TRANSFORM = P.make_window(*CENTRE)
if REFRESH or not os.path.exists(os.path.join(SNAP, "metadata.json")):
    print("Téléchargement OSM (long)…")
    f, Gw, Gd = P.fetch_snapshot(WIN)
    meta = P.save_snapshot(SNAP, WIN, f, Gw, Gd, datetime.datetime.now(datetime.timezone.utc), list(CENTRE))
else:
    f, Gw, Gd, meta = P.load_snapshot(SNAP)
    print("Instantané figé relu depuis", SNAP)
assert tuple(meta["fenetre_bounds_utm"]) == WIN.bounds, "la fenêtre ne correspond pas à l'instantané"
print("Zone      :", meta["zone"])
print("Centre    :", meta["centre_lat_lon"], "(lat, lon WGS84)")
print("Projection:", meta["crs_metrique"], "| fenêtre UTM :", WIN.bounds)
print("Extraction OSM (UTC) :", meta["extraction_osm_utc"])
print("Éléments OSM :", len(f), "| graphe piéton :", len(Gw.nodes), "nœuds,", len(Gw.edges), "arêtes")
""")

md("""
## 3. Les cinq couches binaires

Toutes les couches partagent la même grille (128 × 128, ligne 0 = nord, 1 = présent).

| Couche | Définition |
|---|---|
| `batiments_residentiels` | bâtiments avec un tag résidentiel OSM (`apartments`, `house`…) **ou** `building=yes` sans autre usage, situé dans un polygone `landuse=residential` (**inféré**, confiance faible) |
| `voirie` | routes du graphe « drive », épaissies selon le type (4 à 14 m) |
| `espaces_verts` | parcs, jardins, `village_green`, herbe, bois — **tous**, publics ou non (l'accessibilité est traitée à part) |
| `parcelles_candidates` | voir §4 (hypothétiques) |
| `obstacles` | bâtiments non résidentiels/indéterminés, eau, voie ferrée, piscines/terrains de sport/stade, emprises industrielles, cimetière, chantiers, parkings et autres polygones `amenity` |
""")
code("""
# --- bâtiments
bat = P.classify_buildings(f, WIN)
res = bat[bat.usage == "residentiel"]
print(bat.groupby(["usage", "preuve"]).size().to_string())

# --- voirie
voirie_poly = P.roads_polygons(Gd, WIN)

# --- espaces verts
poly = f[f.geom_type.isin(["Polygon", "MultiPolygon"])]
est_vert = (P.col(poly, "leisure").isin(["park", "garden"]) | P.col(poly, "landuse").isin(["village_green", "grass", "recreation_ground", "meadow"])
            | P.col(poly, "natural").isin(["wood", "scrub", "grassland"]))
verts = poly[est_vert]

# --- obstacles
obst_geoms = list(bat[bat.usage != "residentiel"].geometry)
obst_geoms += list(poly[P.col(poly, "natural") == "water"].geometry)
obst_geoms += list(poly[P.col(poly, "leisure").isin(["swimming_pool", "pitch", "stadium", "sports_centre"])].geometry)
obst_geoms += list(poly[P.col(poly, "landuse").isin(["industrial", "cemetery", "construction", "railway", "retail", "military"])].geometry)
obst_geoms += list(poly[P.col(poly, "amenity").notna() & P.col(poly, "building").isna()].geometry)
lignes = f[f.geom_type.isin(["LineString", "MultiLineString"])]
obst_geoms += [g.buffer(5) for g in lignes[P.col(lignes, "railway").notna() | P.col(lignes, "waterway").notna()].geometry]
print("verts :", len(verts), "| obstacles (géométries) :", len(obst_geoms))
""")

md("""
## 4. Parcelles candidates (hypothétiques)

OSM ne contient **pas** de cadastre : une zone vide n'est pas un terrain disponible. Deux sources, toutes deux marquées *hypothétique* :

1. `osm_landuse_brownfield` : polygones OSM `landuse=brownfield` (friche déclarée par un contributeur) ;
2. `derive_espace_libre` : espace **non couvert** par bâtiments (+3 m), voirie, chemins (+2 m), espaces verts, obstacles ni autre emprise
   OSM, de **400 à 4 000 m²**, largeur ≥ 12 m (ouverture morphologique), compact (≥ 0,5) et à ≤ 15 m du réseau piéton.
   Les zones libres **> 4 000 m²** sont rejetées : dans Guéliz ce sont des îlots entiers dont les bâtiments ne sont pas cartographiés
   (données OSM incomplètes), pas des terrains vacants. Leur nombre est reporté comme donnée manquante.

Seul un contrôle terrain/cadastral/municipal peut confirmer propriété, constructibilité ou disponibilité.
""")
code("""
WALK_E = ox.graph_to_gdfs(Gw, nodes=False)
walk_union = WALK_E.geometry.union_all()

occupe = [g.buffer(3) for g in bat.geometry] + list(voirie_poly) + [g.buffer(2) for g in WALK_E.geometry.clip(WIN.buffer(50))]
occupe += list(verts.geometry) + obst_geoms
autres = poly[P.col(poly, "landuse").notna() & ~P.col(poly, "landuse").isin(["residential", "brownfield"])]
occupe += list(autres.geometry)
libre = WIN.difference(unary_union(occupe))
libre = libre.buffer(-6).buffer(6)                      # supprime les bandes < 12 m
comps = [g for g in (libre.geoms if hasattr(libre, "geoms") else [libre]) if not g.is_empty]

rows = []; n_ilots_rejetes = 0
for g in comps:
    compact = g.area / g.convex_hull.area
    d_res = g.distance(walk_union)
    if g.area > 4000:
        n_ilots_rejetes += 1; continue
    if g.area >= 400 and compact >= 0.5 and d_res <= 15:
        rows.append(dict(source="derive_espace_libre", geometry=g, compacite=round(compact, 2), dist_chemin_m=round(d_res, 1),
                         raison="Espace libre de toute emprise OSM (bâti, voirie, vert, obstacle), compact, longeant le réseau piéton",
                         incertitude="Peut être un terrain privé, bâti non cartographié, parking ou voirie informelle ; propriété inconnue"))
for _, r in poly[P.col(poly, "landuse") == "brownfield"].iterrows():
    g = r.geometry.intersection(WIN)
    if not g.is_empty and g.area >= 100:
        rows.append(dict(source="osm_landuse_brownfield", geometry=g, compacite=round(g.area / g.convex_hull.area, 2),
                         dist_chemin_m=round(g.distance(walk_union), 1),
                         raison="Friche (landuse=brownfield) déclarée par un contributeur OSM",
                         incertitude="Statut foncier et dépollution inconnus ; peut être en projet de construction"))
parc = gpd.GeoDataFrame(rows, geometry="geometry", crs=P.CRS_M) if rows else gpd.GeoDataFrame(columns=["geometry"], crs=P.CRS_M)
if len(parc):
    parc = parc.reset_index(drop=True)
    parc.insert(0, "id_parcelle", [f"P{i+1:02d}" for i in range(len(parc))])
    parc["surface_m2"] = parc.geometry.area.round(1)
    parc["statut"] = "hypothétique"
    parc["date_extraction_osm"] = meta["extraction_osm_utc"][:10]
print(f"{len(parc)} parcelle(s) candidate(s) hypothétique(s) ; {n_ilots_rejetes} grande(s) zone(s) libre(s) > 4000 m² rejetée(s) (îlots probablement non cartographiés)")
parc.drop(columns="geometry").head(20)
""")

md("## 5. Rasterisation et export des couches")
code("""
L = {}
L["batiments_residentiels"] = P.rasterize(list(res.geometry), TRANSFORM)
L["voirie"] = P.rasterize(list(voirie_poly), TRANSFORM, all_touched=True)
L["espaces_verts"] = P.rasterize(list(verts.geometry), TRANSFORM)
L["obstacles"] = P.rasterize(obst_geoms, TRANSFORM)
L["parcelles_candidates"] = P.rasterize(list(parc.geometry) if len(parc) else [], TRANSFORM)
# les parcelles ne doivent pas écraser une autre couche (bâti, route, vert, obstacle)
autres_couches = L["batiments_residentiels"] | L["voirie"] | L["espaces_verts"] | L["obstacles"]
L["parcelles_candidates"] = (L["parcelles_candidates"] & ~autres_couches).astype(np.uint8)

stack = np.stack([L[k] for k in P.LAYERS]).astype(np.uint8)
assert stack.shape == (5, 128, 128) and set(np.unique(stack)) <= {0, 1}
os.makedirs(os.path.join(OUT, "couches"), exist_ok=True)
for k in P.LAYERS:
    np.save(os.path.join(OUT, "couches", f"{k}.npy"), L[k])
np.savez_compressed(os.path.join(OUT, "carte_pilote_5couches.npz"), carte=stack, couches=np.array(P.LAYERS))
with rasterio.open(os.path.join(OUT, "carte_pilote_5couches.tif"), "w", driver="GTiff", height=128, width=128, count=5,
                   dtype="uint8", crs=P.CRS_M, transform=TRANSFORM) as dst:
    dst.write(stack)
    for i, k in enumerate(P.LAYERS, 1):
        dst.set_band_description(i, k)
print({k: f"{int(L[k].sum())} px = {int(L[k].sum())*25} m²" for k in P.LAYERS})
print("Pixels appartenant à >1 couche :", int((stack.sum(0) > 1).sum()), "(normal : ex. route sous bâtiment, vert/obstacle)")
""")

md("""
## 6. Réseau piéton, origines résidentielles, entrées de parcs

* **Réseau** : graphe OSMnx `walk`, longueurs d'arête en **mètres** (zone étendue de 500 m).
* **Origines** : un point par bâtiment résidentiel (`representative_point`) **dans le carré** ; aucune donnée de population → chaque origine pèse 1.
* **Parcs accessibles** : `leisure=park`, ou `garden` nommé, sans `access=private/no/customers`, **absence de tag = supposé public** (hypothèse).
* **Entrées** (A400 principal) : nœuds OSM `entrance=*` ou `barrier=entrance` à ≤ 15 m du contour d'un parc accessible, **y compris hors du carré**.
* Variantes de sensibilité : + `barrier=gate` (portes, possiblement fermées) et + points où une voie piétonne **croise** le contour (entrée *inférée*).
""")
code("""
pts = f[f.geom_type == "Point"]
parcs_acc = poly[(P.col(poly, "leisure") == "park") | ((P.col(poly, "leisure") == "garden") & P.col(poly, "name").notna())]
parcs_acc = parcs_acc[~P.col(parcs_acc, "access").isin(["private", "no", "customers"])].copy()
parcs_acc["nom"] = parcs_acc["name"].fillna("(sans nom)")
bord = {i: g.boundary for i, g in parcs_acc.geometry.items()}

def entrees(mask_pts, type_):
    out = []
    for _, p in pts[mask_pts].iterrows():
        for i, b in bord.items():
            if p.geometry.distance(b) <= 15:
                out.append(dict(genre=type_, parc=parcs_acc.loc[i, "nom"], osm_id=p["id"], geometry=p.geometry)); break
    return out

ent_tag = entrees(P.col(pts, "entrance").notna() | (P.col(pts, "barrier") == "entrance"), "entree_osm")
ent_gate = entrees(P.col(pts, "barrier") == "gate", "porte_osm")
inf = []
for i, b in bord.items():
    for _, e in WALK_E.iterrows():
        x = e.geometry.intersection(b)
        for q in ([x] if x.geom_type == "Point" else list(getattr(x, "geoms", []))):
            if q.geom_type == "Point":
                inf.append(dict(genre="inferee_croisement", parc=parcs_acc.loc[i, "nom"], osm_id=None, geometry=q))
ent_all = gpd.GeoDataFrame(ent_tag + ent_gate + inf, crs=P.CRS_M)
ent_all["dans_carre"] = ent_all.within(WIN)
print(ent_all.groupby(["genre", "dans_carre"]).size().to_string())
print("Parcs accessibles (zone étendue) :", ", ".join(parcs_acc.nom))

ori = gpd.GeoDataFrame({"id_origine": [f"R{i+1:03d}" for i in range(len(res))], "preuve": res["preuve"].values,
                        "osm_id": res["id"].values}, geometry=res.representative_point().values, crs=P.CRS_M)
ori = ori[ori.within(WIN)].reset_index(drop=True)
print("Origines résidentielles dans le carré :", len(ori))

Gu = Gw.to_undirected()
comp = nx.number_connected_components(Gu)
lg = sum(d["length"] for *_, d in Gu.edges(data=True))
print(f"Réseau piéton : {len(Gu.nodes)} nœuds, {len(Gu.edges)} arêtes, {lg/1000:.1f} km, {comp} composantes connexes")
""")

md("""
## 7. A400 initial

$$A_{400}=\\frac{1}{N}\\sum_{i=1}^{N}\\mathbf 1\\left[\\min_{p\\in P} d_G(r_i,p)\\le 400\\,\\text{m}\\right]$$

La distance = segment origine→nœud le plus proche + plus court chemin sur le réseau piéton + segment nœud→entrée. Les entrées hors carré sont utilisées.
""")
code("""
O = np.array([[p.x, p.y] for p in ori.geometry])
def run(types):
    E = ent_all[ent_all.genre.isin(types)]
    E = E.assign(w=E.geometry.to_wkt()).drop_duplicates("w").drop(columns="w")
    XY = np.array([[p.x, p.y] for p in E.geometry]) if len(E) else np.empty((0, 2))
    r, H, att = P.a400(Gw, O, XY, SEUIL_M)
    return r, H, E, XY, att
res_a, H, E_main, XY_main, ATT_main = run(["entree_osm"])
num, den = int(res_a.ok.sum()), len(res_a)
A400 = num / den
print(f"A400 (entrées OSM étiquetées) = {num} / {den} = {A400:.3f}")
sens = {}
for nom, t in {"+ portes (barrier=gate)": ["entree_osm", "porte_osm"],
               "+ croisements inférés": ["entree_osm", "inferee_croisement"],
               "toutes": ["entree_osm", "porte_osm", "inferee_croisement"]}.items():
    r = run(t)[0]; sens[nom] = (int(r.ok.sum()), den)
    print(f"   variante {nom:28s}: {sens[nom][0]} / {den} = {sens[nom][0]/den:.3f}")
print("Raccord origine→arête : médiane %.1f m, max %.1f m ; origines sans entrée atteignable : %d"
      % (res_a.snap_m.median(), res_a.snap_m.max(), int(np.isinf(res_a.dist_m).sum())))
""")

md("""
## 8. Carte en couleur, légende et trajet exemple
""")
code("""
COUL = {"batiments_residentiels": "#d95f02", "voirie": "#555555", "espaces_verts": "#4daf4a",
        "parcelles_candidates": "#e7298a", "obstacles": "#7570b3"}
img = np.ones((128, 128, 3))
for k in ["espaces_verts", "voirie", "obstacles", "batiments_residentiels", "parcelles_candidates"]:  # ordre d'empilement
    img[L[k] == 1] = matplotlib.colors.to_rgb(COUL[k])
x0, y0, x1, y1 = WIN.bounds
ext = (x0, x1, y0, y1)

def base(ax):
    ax.imshow(img, extent=ext, origin="upper", interpolation="nearest")
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_xlabel("x UTM 29N (m)"); ax.set_ylabel("y UTM 29N (m)")

# trajet : parmi les origines à ≤ 400 m, celle dont la distance est la plus proche de 300 m (cas illustratif)
ok = res_a[res_a.ok]
i_star = (ok.dist_m - 300).abs().idxmin() if len(ok) else None
path_len = None
if i_star is not None:
    trajet = P.build_path(Gw, H, res_a.loc[i_star], ori.geometry[i_star], ATT_main, XY_main)
    path_len = float(res_a.dist_m[i_star])
    print(f"Trajet exemple : origine {ori.id_origine[i_star]} → entrée, longueur calculée {path_len:.0f} m "
          f"(tracé affiché : {trajet.length:.0f} m en lignes droites entre nœuds ; dont {res_a.snap_m[i_star]:.0f} m de raccord au réseau)")

fig, ax = plt.subplots(figsize=(9, 9)); base(ax)
ax.plot(*zip(*[(g.x, g.y) for g in ori.geometry]), ".", ms=3, c="k", label="origine résidentielle")
for t, mk, c in [("entree_osm", "^", "yellow"), ("porte_osm", "s", "cyan"), ("inferee_croisement", "x", "red")]:
    s = ent_all[(ent_all.genre == t) & ent_all.within(WIN.buffer(60))]
    if len(s): ax.scatter(s.geometry.x, s.geometry.y, marker=mk, c=c, edgecolors="k", s=70, zorder=5, label=f"entrée : {t}")
if i_star is not None:
    ax.plot(*trajet.xy, "-", c="blue", lw=3, zorder=6, label=f"trajet exemple : {path_len:.0f} m")
hand = [Patch(color=COUL[k], label=k.replace("_", " ")) for k in P.LAYERS] + [Patch(color="white", ec="k", label="fond : aucune couche")]
l1 = ax.legend(handles=hand, loc="upper left", title="Couches (128×128, 5 m/px)", fontsize=8, framealpha=.9)
ax.add_artist(l1); ax.legend(loc="lower left", fontsize=8, framealpha=.9)
ax.set_title(f"Pilote Guéliz / Park Harti — A400 = {num}/{den} = {A400:.2f}\\n"
             f"OSM extrait le {meta['extraction_osm_utc'][:10]} · EPSG:32629 · parcelles = HYPOTHÉTIQUES", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "carte_pilote.png"), dpi=130)
plt.close(fig)
from IPython.display import Image, display
display(Image(os.path.join(OUT, "carte_pilote.png")))
""")

md("""
## 9. Export : parcelles, réseau, origines, entrées, couverture des annotations
""")
code("""
# --- parcelles : contour (géométrie), surface, source, raison, statut, incertitude
if len(parc):
    parc.to_file(os.path.join(OUT, "parcelles_candidates.gpkg"), driver="GPKG")
    parc.to_crs(4326).to_file(os.path.join(OUT, "parcelles_candidates.geojson"), driver="GeoJSON")
    pd.DataFrame(parc.assign(contour_wkt_utm=parc.geometry.to_wkt()).drop(columns="geometry")).to_csv(
        os.path.join(OUT, "parcelles_candidates.csv"), index=False)
# --- réseau piéton (longueurs en m)
ox.save_graphml(Gw, os.path.join(OUT, "reseau_pieton.graphml"))
ar = ox.graph_to_gdfs(Gw, nodes=False).reset_index()
ar[["u", "v", "length", "highway", "geometry"]].assign(highway=lambda d: d.highway.astype(str)).to_file(os.path.join(OUT, "reseau_pieton_aretes.gpkg"), driver="GPKG")
# --- origines et entrées
ori.assign(snap_m=res_a.snap_m.round(1), dist_entree_m=res_a.dist_m.replace(np.inf, np.nan).round(1), a400_ok=res_a.ok).to_file(os.path.join(OUT, "origines_residentielles.gpkg"), driver="GPKG")
ent_all.to_file(os.path.join(OUT, "entrees_parcs.gpkg"), driver="GPKG")
with open(os.path.join(OUT, "a400_initial.json"), "w") as fh:
    json.dump({"A400": A400, "numerateur": num, "denominateur": den, "seuil_m": SEUIL_M,
               "definition_entrees": "entrance=* ou barrier=entrance à <=15 m du contour d'un parc accessible (inclut hors carré)",
               "variantes_sensibilite": {k: {"num": a, "den": b, "A400": a / b} for k, (a, b) in sens.items()},
               "trajet_exemple_m": path_len}, fh, indent=2, ensure_ascii=False)

# --- tableau de couverture des annotations
n_ent_tag = ent_all[ent_all.genre == "entree_osm"].geometry.to_wkt().nunique()
n_ent_in = ent_all[(ent_all.genre == "entree_osm") & ent_all.dans_carre].geometry.to_wkt().nunique()
inf_res = int((ori.preuve == "infere_landuse_residential").sum())
cov = [
 ("points_residentiels", len(ori), "présent — confiance faible", f"{len(ori)-inf_res} par tag OSM explicite, {inf_res} inférés (building=yes dans un landuse=residential de ~8,8 km²) ; usage réel non vérifié ; pas de population"),
 ("batiments_non_residentiels_ou_indetermines", int((bat.usage != 'residentiel').sum()), "info", "classés obstacles ; peuvent contenir des logements non étiquetés"),
 ("entrees_parc_osm_etiquetees", n_ent_tag, "présent" if n_ent_tag else "MANQUANT", f"{n_ent_in} dans le carré, {n_ent_tag-n_ent_in} dans la marge de 500 m ; les parcs sans entrée étiquetée ne sont pas desservis dans le calcul principal"),
 ("portes_barrier_gate_pres_des_parcs", ent_all[ent_all.genre=='porte_osm'].geometry.to_wkt().nunique(), "incertain", "porte peut être fermée / privée"),
 ("entrees_inferees_croisement_chemin_contour", ent_all[ent_all.genre=='inferee_croisement'].geometry.to_wkt().nunique(), "inféré", "utilisées seulement en variante de sensibilité"),
 ("parcelles_candidates", len(parc), "hypothétique" if len(parc) else "MANQUANT", f"{n_ilots_rejetes} zones libres > 4000 m² rejetées (îlots non cartographiés, bâti OSM incomplet) ; aucun cadastre ; propriété, constructibilité et disponibilité inconnues ; à valider sur le terrain/auprès de la commune"),
 ("reseau_pieton_noeuds", len(Gu.nodes), "présent", f"{len(Gu.edges)} arêtes, {lg/1000:.1f} km, longueurs en m, {comp} composantes connexes (rues non reliées → des origines peuvent être coupées)"),
 ("origines_raccord_gt_50m_au_reseau", int((res_a.snap_m > 50).sum()), "contrôle", f"raccord médian {res_a.snap_m.median():.1f} m ; max {res_a.snap_m.max():.1f} m (bâti intérieur d'îlot, ruelles non cartographiées)"),
 ("origines_sans_entree_atteignable", int(np.isinf(res_a.dist_m).sum()), "contrôle", "dans la composante du réseau, aucune entrée trouvée"),
 ("donnees_population", 0, "MANQUANT", "A400 = proportion d'origines résidentielles, pas de population"),
 ("acces_parcs_tag_access", int(parcs_acc['access'].isna().sum()) if 'access' in parcs_acc else len(parcs_acc), "incertain", "parcs sans tag access supposés publics ; horaires/clôtures inconnus"),
 ("trottoirs_passages_pietons", 0, "NON EVALUE", "le graphe 'walk' contient des voies piétonnes mais pas la qualité/continuité réelle (obstacles, escaliers, passages)"),
 ("donnees_synthetiques", 0, "aucune", "toutes les données proviennent d'OSM"),
]
cov = pd.DataFrame(cov, columns=["element", "valeur", "etat", "commentaire"])
cov.to_csv(os.path.join(OUT, "couverture_annotations.csv"), index=False)
cov
""")

md("## 10. Résultat final")
code("""
print(f"A400 initial = {num} / {den} = {A400:.3f}   (entrées OSM étiquetées, seuil {SEUIL_M:.0f} m)")
for k, (a, b) in sens.items(): print(f"   sensibilité {k}: {a}/{b} = {a/b:.3f}")
print(f"Trajet exemple : {path_len:.0f} m" if path_len else "Aucun trajet ≤ 400 m trouvé : voir couverture_annotations.csv")
print()
for p in sorted(os.listdir(OUT)):
    q = os.path.join(OUT, p)
    print(("[dossier] " if os.path.isdir(q) else f"{os.path.getsize(q)/1024:8.1f} Ko  ") + os.path.relpath(q, ROOT))
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "notebooks/01_pilote_marrakech.ipynb")
