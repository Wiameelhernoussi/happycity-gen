"""Fonctions utilitaires du pilote HappyCity Gen (zone pilote Marrakech).

Ce module est volontairement court et lisible : le notebook
`notebooks/01_pilote_marrakech.ipynb` appelle ces fonctions et commente chaque étape.
"""
import time, json, warnings
import numpy as np, geopandas as gpd, pandas as pd, networkx as nx
import osmnx as ox
from shapely.geometry import box, Point
from rasterio.transform import from_origin
from rasterio import features as rfeatures

CRS_M = "EPSG:32629"   # UTM 29N : métrique, adapté à Marrakech (~ -8° de longitude)
RES_M, SIZE_M = 5, 640  # 5 m / pixel, 640 m  -> 128 x 128 pixels
N_PX = SIZE_M // RES_M

# Tags OSM qui désignent explicitement un logement
TAGS_RESIDENTIELS = {"residential", "apartments", "house", "detached", "semidetached_house",
                     "terrace", "dormitory", "villa", "bungalow"}
LAYERS = ["batiments_residentiels", "voirie", "espaces_verts", "parcelles_candidates", "obstacles"]


def retry(fn, *a, tries=5, **k):
    """Overpass est parfois instable : on réessaie avec une pause croissante."""
    for i in range(tries):
        try:
            return fn(*a, **k)
        except Exception as e:  # réseau, quota, coupure...
            print(f"  tentative {i+1}/{tries} échouée : {type(e).__name__}")
            if i == tries - 1:
                raise
            time.sleep(5 * (i + 1))


def make_window(lat, lon, size_m=SIZE_M, res=RES_M):
    """Carré de `size_m` mètres centré sur (lat, lon), aligné sur la grille de `res` m.
    Retourne (polygone UTM, transform rasterio). Ligne 0 de l'image = bord nord."""
    cx, cy = gpd.GeoSeries([Point(lon, lat)], crs=4326).to_crs(CRS_M).iloc[0].coords[0]
    x0 = round((cx - size_m / 2) / res) * res
    y0 = round((cy - size_m / 2) / res) * res
    poly = box(x0, y0, x0 + size_m, y0 + size_m)
    return poly, from_origin(x0, y0 + size_m, res, res)


def fetch_snapshot(win_m, margin_m=500):
    """Télécharge OSM : éléments (zone étendue) + graphes piéton et routier.
    Retourne (features_gdf UTM, G_walk UTM, G_drive UTM)."""
    ext = win_m.buffer(margin_m, join_style=2)
    ext_ll = gpd.GeoSeries([ext], crs=CRS_M).to_crs(4326).iloc[0]
    tags = {"building": True, "landuse": True, "leisure": True, "natural": True,
            "waterway": True, "railway": True, "amenity": True, "shop": True,
            "tourism": True, "office": True, "entrance": True, "barrier": ["gate", "entrance"]}
    f = retry(ox.features_from_polygon, ext_ll, tags).reset_index()
    f = f.to_crs(CRS_M)
    Gw = ox.project_graph(retry(ox.graph_from_polygon, ext_ll, network_type="walk",
                                simplify=True, retain_all=True), to_crs=CRS_M)
    Gd = ox.project_graph(retry(ox.graph_from_polygon, ext_ll, network_type="drive",
                                simplify=True, retain_all=True), to_crs=CRS_M)
    return f, Gw, Gd


def col(df, name):
    return df[name] if name in df.columns else pd.Series([None] * len(df), index=df.index)


def classify_buildings(f, win_m):
    """Classe les bâtiments de la fenêtre. Retourne un GeoDataFrame avec `usage` et `preuve`."""
    b = f[f.geom_type.isin(["Polygon", "MultiPolygon"]) & col(f, "building").notna()].copy()
    b = b[b.intersects(win_m)]
    lu = f[f.geom_type.isin(["Polygon", "MultiPolygon"]) & (col(f, "landuse") == "residential")]
    lu_union = lu.geometry.union_all() if len(lu) else None
    autre = (col(b, "amenity").notna() | col(b, "shop").notna() | col(b, "tourism").notna()
             | col(b, "office").notna())
    in_lu = b.representative_point().within(lu_union) if lu_union is not None else pd.Series(False, index=b.index)
    tag_res = b["building"].isin(TAGS_RESIDENTIELS)
    inf = (~tag_res) & (b["building"] == "yes") & (~autre) & in_lu
    b["usage"], b["preuve"] = "non_residentiel_ou_indetermine", "aucune"
    b.loc[inf, ["usage", "preuve"]] = ["residentiel", "infere_landuse_residential"]
    b.loc[tag_res & ~autre, ["usage", "preuve"]] = ["residentiel", "tag_building_osm"]
    return b


WIDTH = {"motorway": 14, "trunk": 14, "primary": 12, "secondary": 10, "tertiary": 8,
         "residential": 6, "unclassified": 6, "living_street": 5, "service": 4}


def roads_polygons(Gd, win_m):
    """Voirie routière (graphe 'drive') épaissie selon le type de route."""
    e = ox.graph_to_gdfs(Gd, nodes=False).reset_index(drop=True)
    hw = e["highway"].apply(lambda h: h[0] if isinstance(h, list) else h)
    w = hw.map(WIDTH).fillna(5)
    g = [geom.buffer(wi / 2, cap_style=2) for geom, wi in zip(e.geometry, w)]
    return gpd.GeoSeries(g, crs=CRS_M).clip(win_m)


def rasterize(geoms, transform, all_touched=False):
    geoms = [g for g in geoms if g is not None and not g.is_empty]
    if not geoms:
        return np.zeros((N_PX, N_PX), np.uint8)
    return rfeatures.rasterize(((g, 1) for g in geoms), out_shape=(N_PX, N_PX), transform=transform,
                               fill=0, all_touched=all_touched, dtype="uint8")


def _attach(Gw, xy):
    """Projette chaque point sur l'arête piétonne la plus proche.
    Retourne une liste de (u, v, key, snap_m, pos_depuis_u_m, longueur_arete_m)."""
    from shapely.geometry import LineString
    edges, dist = ox.distance.nearest_edges(Gw, xy[:, 0], xy[:, 1], return_dist=True)
    out = []
    for (u, v, k), s, (x, y) in zip(edges, dist, xy):
        d = Gw.edges[u, v, k]
        g = d.get("geometry") or LineString([(Gw.nodes[u]["x"], Gw.nodes[u]["y"]), (Gw.nodes[v]["x"], Gw.nodes[v]["y"])])
        L = float(d["length"]); pos = g.project(Point(x, y)) / g.length * L if g.length > 0 else 0.0
        out.append((u, v, k, float(s), float(pos), L))
    return out


def a400(Gw, origins_xy, entrance_xy, seuil=400.0):
    """A400 = part des origines dont la distance de marche à une entrée est <= seuil.
    Origines et entrées sont projetées sur l'arête la plus proche (le graphe simplifié n'a que des
    carrefours). Distance = raccord origine + chemin réseau (m) + raccord entrée.
    Retourne (DataFrame par origine, graphe auxiliaire H, rattachements entrées)."""
    H = nx.Graph()
    for u, v, d in Gw.to_undirected().edges(data=True):
        if not H.has_edge(u, v) or H[u][v]["length"] > d["length"]:
            H.add_edge(u, v, length=float(d["length"]))
    att_o = _attach(Gw, origins_xy)
    att_e = _attach(Gw, entrance_xy) if len(entrance_xy) else []
    def add(a, b, w):
        if not H.has_edge(a, b) or H[a][b]["length"] > w:
            H.add_edge(a, b, length=w)
    for j, (u, v, k, s, pos, L) in enumerate(att_e):
        add("SRC", u, s + pos); add("SRC", v, s + L - pos)
    d = nx.single_source_dijkstra_path_length(H, "SRC", weight="length") if att_e else {}
    rows = []
    for i, (u, v, k, s, pos, L) in enumerate(att_o):
        cu, cv = d.get(u, np.inf) + pos, d.get(v, np.inf) + L - pos
        tot = s + min(cu, cv); via = u if cu <= cv else v
        for (u2, v2, k2, s2, pos2, L2) in att_e:          # entrée sur la même arête : trajet direct
            if {u2, v2} == {u, v} and k2 == k:
                direct = s + s2 + abs(pos - pos2)
                if direct < tot: tot, via = direct, "DIRECT"
        rows.append(dict(u=u, v=v, pos_m=pos, snap_m=s, dist_m=tot, via=via, ok=bool(tot <= seuil)))
    return pd.DataFrame(rows), H, att_e


def build_path(Gw, H, row, origin_pt, att_e=None, entrance_xy=None):
    """Géométrie (LineString UTM) du plus court chemin origine -> entrée. Longueur exacte = row.dist_m."""
    from shapely.geometry import LineString
    def seg(a, b):
        best = None
        for x, y in ((a, b), (b, a)):
            if Gw.has_edge(x, y):
                for k, d in Gw[x][y].items():
                    if best is None or d["length"] < best[1]["length"]: best = ((x, y), d)
        (x, y), d = best
        g = d.get("geometry") or LineString([(Gw.nodes[x]["x"], Gw.nodes[x]["y"]), (Gw.nodes[y]["x"], Gw.nodes[y]["y"])])
        c = list(g.coords)
        return c if x == a else c[::-1]
    if row["via"] == "DIRECT":                      # origine et entrée sur la même arête
        j = min(range(len(att_e)), key=lambda j: abs(att_e[j][4] - row["pos_m"]))
        return LineString([(origin_pt.x, origin_pt.y), tuple(entrance_xy[j])])
    nodes = nx.shortest_path(H, "SRC", row["via"], weight="length")[1:][::-1]   # via -> ... -> entrée
    pts = [(origin_pt.x, origin_pt.y), (Gw.nodes[nodes[0]]["x"], Gw.nodes[nodes[0]]["y"])]
    for a, b in zip(nodes[:-1], nodes[1:]):
        pts += seg(a, b)[1:]
    if att_e:                                        # dernier tronçon : nœud -> entrée (même coût que dans H)
        last = nodes[-1]; best = None
        for j, (u, v, k, s_, pos, L) in enumerate(att_e):
            c = s_ + pos if last == u else (s_ + L - pos if last == v else np.inf)
            if best is None or c < best[0]: best = (c, j)
        if best and np.isfinite(best[0]): pts.append(tuple(entrance_xy[best[1]]))
    return LineString(pts)


# ---------------------------------------------------------------- instantané OSM
def save_snapshot(dirpath, win_m, f, Gw, Gd, extracted_at, center, extra=None):
    """Fige les données OSM brutes (reproductibilité hors ligne) + métadonnées."""
    import os
    os.makedirs(dirpath, exist_ok=True)
    g = f.copy()
    for c in g.columns:  # le GPKG n'accepte pas les listes/dicts
        if c != "geometry" and g[c].map(lambda v: isinstance(v, (list, dict, tuple))).any():
            g[c] = g[c].astype(str)
    p = os.path.join(dirpath, "osm_snapshot.gpkg")
    if os.path.exists(p):
        os.remove(p)
    for name, kinds in {"points": ["Point"], "lignes": ["LineString", "MultiLineString"],
                        "polygones": ["Polygon", "MultiPolygon"]}.items():
        sub = g[g.geom_type.isin(kinds)]
        if len(sub):
            sub.to_file(p, layer=name, driver="GPKG")
    ox.save_graphml(Gw, os.path.join(dirpath, "reseau_pieton.graphml"))
    ox.save_graphml(Gd, os.path.join(dirpath, "reseau_routier.graphml"))
    meta = {"zone": "Marrakech - Gueliz / Park Harti", "centre_lat_lon": center, "crs_metrique": CRS_M,
            "fenetre_bounds_utm": list(win_m.bounds), "taille_m": SIZE_M, "resolution_m_par_pixel": RES_M,
            "pixels": [N_PX, N_PX], "marge_reseau_m": 500,
            "extraction_osm_utc": extracted_at.isoformat(), "source": "OpenStreetMap via OSMnx " + ox.__version__,
            "licence": "ODbL - (c) contributeurs OpenStreetMap"}
    meta.update(extra or {})
    json.dump(meta, open(os.path.join(dirpath, "metadata.json"), "w"), indent=2, ensure_ascii=False)
    return meta


def load_snapshot(dirpath):
    import os
    p = os.path.join(dirpath, "osm_snapshot.gpkg")
    parts = [gpd.read_file(p, layer=l) for l in ("points", "lignes", "polygones")
             if l in gpd.list_layers(p)["name"].tolist()]
    f = pd.concat(parts, ignore_index=True)
    f = gpd.GeoDataFrame(f, geometry="geometry", crs=CRS_M)
    Gw = ox.load_graphml(os.path.join(dirpath, "reseau_pieton.graphml"))
    Gd = ox.load_graphml(os.path.join(dirpath, "reseau_routier.graphml"))
    meta = json.load(open(os.path.join(dirpath, "metadata.json")))
    return f, Gw, Gd, meta
