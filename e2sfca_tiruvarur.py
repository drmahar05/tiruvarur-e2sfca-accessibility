"""
Spatial accessibility to public primary healthcare and dental services in
Tiruvarur district, Tamil Nadu, India: an E2SFCA analysis.

Author: Mahalakshmi Raja Gopala Santhana Krishnan, BDS
ORCID: 0009-0008-9204-7020
Preprint DOI: 10.5281/zenodo.25438805
"""

import os
import numpy as np
import pandas as pd
import geopandas as gpd
import osmnx as ox
import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from libpysal.weights import Queen
from esda.moran import Moran, Moran_Local

# ---------------------------------------------------------------------------
# 1. Configuration & Relative Paths
# ---------------------------------------------------------------------------
DATA_DIR = "data"
OUTPUT_DIR = "outputs"
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

NETWORK_PATH = os.path.join(DATA_DIR, "tiruvarur_buffer.graphml")
DISTRICT_FACILITIES_PATH = os.path.join(DATA_DIR, "facilities_tiruvarur.csv")
BUFFER_FACILITIES_PATH = os.path.join(DATA_DIR, "buffer_osm.csv")
POPULATION_HEX_PATH = os.path.join(DATA_DIR, "pop_hex_ring25.gpkg")

CAPACITY_WEIGHTS = {"PHC": 1, "TH": 3, "DH": 5}
RANDOM_SEED = 42
PERMUTATIONS = 999


# ---------------------------------------------------------------------------
# 2. Gaussian Distance-Decay Function (in seconds)
# ---------------------------------------------------------------------------
def decay_weight(travel_time_sec: float) -> float:
    """Step-wise Gaussian impedance weights for 15, 30, and 60 min zones."""
    if travel_time_sec <= 900:
        return 1.00
    elif travel_time_sec <= 1800:
        return 0.68
    elif travel_time_sec <= 3600:
        return 0.22
    return 0.00


# ---------------------------------------------------------------------------
# 3. E2SFCA Computation Across Boundary Scenarios
# ---------------------------------------------------------------------------
def compute_e2sfca_scores(
    graph_path: str,
    district_csv: str,
    buffer_csv: str,
    pop_gpkg: str,
) -> gpd.GeoDataFrame:
    """Compute E2SFCA accessibility scores for District-only and 25 km Ring."""
    G = ox.load_graphml(graph_path)
    Gr = G.reverse(copy=True)

    f_dist = pd.read_csv(district_csv)
    f_buf = pd.read_csv(buffer_csv)
    facilities = pd.concat([f_dist, f_buf], ignore_index=True)

    facilities["capacity_weight"] = facilities["capacity_weight"].fillna(
        facilities["type"].map(CAPACITY_WEIGHTS)
    )
    facilities["has_dental_unit"] = np.where(
        facilities["zone"].isna(),
        facilities["has_dental_unit"],
        facilities["type"].isin(["TH", "DH"]).astype(int),
    )

    hex_gdf = gpd.read_file(pop_gpkg)
    centroids_wgs84 = hex_gdf.geometry.centroid.to_crs("EPSG:4326")

    hex_gdf["node"] = ox.distance.nearest_nodes(
        G, X=centroids_wgs84.x.values, Y=centroids_wgs84.y.values
    )
    facilities["node"] = ox.distance.nearest_nodes(
        G, X=facilities["lon"].values, Y=facilities["lat"].values
    )

    # Shortest travel times from each facility up to 60 minutes (3600 seconds)
    travel_times = [
        nx.single_source_dijkstra_path_length(
            Gr, node, cutoff=3600, weight="travel_time"
        )
        for node in facilities["node"].values
    ]

    T = np.array(
        [[d.get(n, 1e9) for n in hex_gdf["node"].values] for d in travel_times]
    )
    W = np.vectorize(decay_weight)(T)

    P = hex_gdf["population"].values
    cap = facilities["capacity_weight"].values
    is_district_hex = (hex_gdf["zone"] == "district").values
    is_district_fac = facilities["zone"].isna().values
    is_dental = (facilities["has_dental_unit"] == 1).values
    all_fac = np.ones(len(facilities), dtype=bool)

    Wd = W[:, is_district_hex]
    Pd = P[is_district_hex]
    Td = T[:, is_district_hex]

    def e2sfca(mask: np.ndarray, W_sub: np.ndarray, P_sub: np.ndarray) -> np.ndarray:
        denom = np.maximum(W_sub @ P_sub, 1.0)
        ratio = cap[mask] / denom
        return (ratio[:, None] * W_sub).sum(axis=0) * 1000.0

    hd = hex_gdf[is_district_hex].copy()

    # Scenario A: District-only | U: Ring supply, district demand | L: Ring-inclusive
    hd["A_all"] = e2sfca(is_district_fac, Wd[is_district_fac], Pd)
    hd["U_all"] = e2sfca(all_fac, Wd, Pd)
    hd["L_all"] = e2sfca(all_fac, W, P)[is_district_hex]

    hd["A_den"] = e2sfca(is_district_fac & is_dental, Wd[is_district_fac & is_dental], Pd)
    hd["U_den"] = e2sfca(is_dental, Wd[is_dental], Pd)
    hd["L_den"] = e2sfca(is_dental, W[is_dental], P)[is_district_hex]

    # Population beyond 15 minutes (900 seconds)
    pct_beyond_15_any_ring = round(Pd[Td[all_fac].min(axis=0) > 900].sum() / Pd.sum() * 100, 1)
    pct_beyond_15_den_dist = round(
        Pd[Td[is_district_fac & is_dental].min(axis=0) > 900].sum() / Pd.sum() * 100, 1
    )
    pct_beyond_15_den_ring = round(
        Pd[Td[is_dental].min(axis=0) > 900].sum() / Pd.sum() * 100, 1
    )

    print(f"Beyond 15 min (All, Ring): {pct_beyond_15_any_ring}%")
    print(f"Beyond 15 min (Dental, District-only): {pct_beyond_15_den_dist}%")
    print(f"Beyond 15 min (Dental, Ring-inclusive): {pct_beyond_15_den_ring}%")

    return hd


# ---------------------------------------------------------------------------
# 4. Spatial Autocorrelation (Moran's I, LISA) & Gini Inequality
# ---------------------------------------------------------------------------
def population_weighted_gini(scores: np.ndarray, pop: np.ndarray) -> float:
    """Compute population-weighted Gini coefficient from Lorenz curve."""
    order = np.argsort(scores)
    x = np.r_[0.0, np.cumsum(pop[order]) / pop.sum()]
    y = np.r_[0.0, np.cumsum((scores * pop)[order]) / (scores * pop).sum()]
    return round(float(1.0 - np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]))), 3)


def analyze_spatial_inequality(hd: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """Run Global Moran's I, Local Moran's I (LISA), and Gini calculations."""
    np.random.seed(RANDOM_SEED)
    w = Queen.from_dataframe(hd, use_index=False)
    w.transform = "r"

    labels = np.array(
        ["Not significant", "High-High", "Low-High", "Low-Low", "High-Low"]
    )

    moran_all = Moran(hd["L_all"].values, w, permutations=PERMUTATIONS)
    moran_den = Moran(hd["L_den"].values, w, permutations=PERMUTATIONS)

    lisa_all = Moran_Local(hd["L_all"].values, w, permutations=PERMUTATIONS)
    lisa_den = Moran_Local(hd["L_den"].values, w, permutations=PERMUTATIONS)

    hd["lisa_all"] = np.where(lisa_all.p_sim < 0.05, labels[lisa_all.q], "Not significant")
    hd["lisa_den"] = np.where(lisa_den.p_sim < 0.05, labels[lisa_den.q], "Not significant")

    gini_all = population_weighted_gini(hd["L_all"].values, hd["population"].values)
    gini_den = population_weighted_gini(hd["L_den"].values, hd["population"].values)

    print(f"Global Moran's I (All / Dental): {moran_all.I:.3f} / {moran_den.I:.3f}")
    print(f"Population-weighted Gini (All / Dental): {gini_all:.3f} / {gini_den:.3f}")

    return hd


# ---------------------------------------------------------------------------
# 5. Publication Figures (Quintile + LISA Maps & Lorenz Curves)
# ---------------------------------------------------------------------------
def generate_figures(hd: gpd.GeoDataFrame, output_dir: str) -> None:
    """Export 300 DPI spatial quintile/LISA panels and Lorenz curves."""
    hd["q_all"] = pd.qcut(hd["L_all"].rank(method="first"), 5, labels=False) + 1
    hd["q_den"] = pd.qcut(hd["L_den"].rank(method="first"), 5, labels=False) + 1

    lisa_colors = {
        "Not significant": "lightgrey",
        "High-High": "blue",
        "Low-High": "lightblue",
        "Low-Low": "red",
        "High-Low": "orange",
    }

    fig, ax = plt.subplots(2, 2, figsize=(12, 14))
    hd.plot(column="q_all", ax=ax[0, 0], cmap="viridis", categorical=True)
    hd.plot(column="q_den", ax=ax[0, 1], cmap="viridis", categorical=True, legend=True)
    hd.plot(color=hd["lisa_all"].map(lisa_colors), ax=ax[1, 0])
    hd.plot(color=hd["lisa_den"].map(lisa_colors), ax=ax[1, 1])

    titles = [
        "A. Access quintiles, all (1 = lowest)",
        "B. Access quintiles, dental (1 = lowest)",
        "C. Clusters, all facilities",
        "D. Clusters, dental facilities",
    ]
    x0, y0, _, _ = hd.total_bounds
    for a, title in zip(ax.ravel(), titles):
        a.set_title(title)
        a.plot([x0 + 3000, x0 + 13000], [y0 + 3000, y0 + 3000], color="k", lw=3)
        a.text(x0 + 8000, y0 + 4000, "10 km", ha="center")
        a.annotate(
            "N",
            xy=(0.93, 0.95),
            xytext=(0.93, 0.84),
            xycoords="axes fraction",
            ha="center",
            arrowprops=dict(arrowstyle="->", lw=1.5),
        )
        a.set_axis_off()

    fig.legend(
        handles=[Patch(color=v, label=k) for k, v in lisa_colors.items()],
        loc="lower center",
        ncol=5,
    )
    plt.savefig(
        os.path.join(output_dir, "fig_final_maps.png"), dpi=300, bbox_inches="tight"
    )
    plt.close(fig)

    # Lorenz Curves
    pop = hd["population"].values
    for col, label in [("L_all", "All facilities"), ("L_den", "Dental-coded")]:
        scores = hd[col].values
        order = np.argsort(scores)
        x = np.r_[0.0, np.cumsum(pop[order]) / pop.sum()]
        y = np.r_[0.0, np.cumsum((scores * pop)[order]) / (scores * pop).sum()]
        g = population_weighted_gini(scores, pop)
        plt.plot(x, y, label=f"{label}, Gini {g:.3f}")

    plt.plot([0, 1], [0, 1], "k--", label="Equality")
    plt.xlabel("Cumulative share of population")
    plt.ylabel("Cumulative share of access")
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(
        os.path.join(output_dir, "fig_final_lorenz.png"), dpi=300, bbox_inches="tight"
    )
    plt.close()


if __name__ == "__main__":
    results = compute_e2sfca_scores(
        NETWORK_PATH,
        DISTRICT_FACILITIES_PATH,
        BUFFER_FACILITIES_PATH,
                POPULATION_HEX_PATH,
    )
    results = analyze_spatial_inequality(results)
    results.to_file(os.path.join(OUTPUT_DIR, "access_lisa_final.gpkg"), driver="GPKG")
    generate_figures(results, OUTPUT_DIR)

