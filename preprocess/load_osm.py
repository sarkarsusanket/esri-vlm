import json
from pathlib import Path
import geopandas as gpd
from shapely.geometry import shape


"""
After this bulk download this in parallel:
cd /data/susanket/vlm/osm/ 

xargs -n 1 -P 4 -a urls.txt bash -c '
  url="$1"
  fname="$(basename "$url")"
  curl -fL -C - -o "$fname" "$url"
' _


"""



def load_polygons_geojson(json_path: str) -> gpd.GeoDataFrame:
    """Load polygons from a GeoJSON FeatureCollection, list of geometries, or {name: geom} dict."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and data.get("type") == "FeatureCollection":
        gdf = gpd.GeoDataFrame.from_features(data["features"], crs="EPSG:4326")
    elif isinstance(data, list):
        geoms = [
            shape(item["geometry"] if "geometry" in item else item) for item in data
        ]
        gdf = gpd.GeoDataFrame(geometry=geoms, crs="EPSG:4326")
    elif isinstance(data, dict):
        geoms = [
            shape(v["geometry"] if isinstance(v, dict) and "geometry" in v else v)
            for v in data.values()
        ]
        gdf = gpd.GeoDataFrame(geometry=geoms, crs="EPSG:4326")
    else:
        raise ValueError("Unsupported polygon JSON structure.")

    gdf = gdf[gdf.geometry.notnull() & ~gdf.geometry.is_empty].copy()
    # Slight buffer (~200 m in degrees) to catch boundary/edge patches safely
    gdf["geometry"] = gdf.geometry.buffer(0.002)
    return gdf


def build_pbf_download_list(
    regions_json: str,
    geofabrik_index_url: str = "https://download.geofabrik.de/index-v1.json",
    out_urls_txt: str = "urls.txt",
) -> list[str]:
    user_polys = load_polygons_geojson(regions_json)
    union_geom = user_polys.union_all()

    index_gdf = gpd.read_file(geofabrik_index_url).to_crs("EPSG:4326")
    # Expects a 'urls' dict containing 'pbf' key in Geofabrik's index-v1.json
    hits = index_gdf[index_gdf.intersects(union_geom)].copy()

    urls = []
    for _, row in hits.iterrows():
        pbf_url = None
        if isinstance(row.get("urls"), dict):
            pbf_url = row["urls"].get("pbf")
        if pbf_url:
            urls.append(pbf_url)

    urls = sorted(set(urls))
    Path(out_urls_txt).write_text("\n".join(urls) + ("\n" if urls else ""), encoding="utf-8")
    print(f"Matched {len(urls)} Geofabrik .osm.pbf extracts -> {out_urls_txt}")
    return urls


if __name__ == "__main__":
    build_pbf_download_list("/data/susanket/vlm/datav2/datav2_sampling_poly.geojson", out_urls_txt="/data/susanket/vlm/osm/urls.txt")