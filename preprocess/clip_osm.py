from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import subprocess


def clip_one_pbf(pbf_path: Path, poly_geojson: Path, out_dir: Path) -> str:
    # Strip "-latest" if present for cleaner output filenames
    stem = pbf_path.name.removesuffix(".osm.pbf").removesuffix("-latest")
    out_path = out_dir / f"{stem}_clipped.osm.pbf"

    cmd = [
        "osmium",
        "extract",
        "-p",
        str(poly_geojson),
        str(pbf_path),
        "-o",
        str(out_path),
        "--overwrite",
    ]
    subprocess.run(cmd, check=True)
    size_mb = out_path.stat().st_size / (1024 * 1024)
    return f"OK: {pbf_path.name} -> {out_path.name} ({size_mb:.1f} MB)"


def clip_all_pbfs(
    pbf_dir: str = "/data/susanket/vlm/osm",
    out_dir: str = "/data/susanket/vlm/osm_pbf",
    poly_geojson: str = "/data/susanket/vlm/datav2/datav2_sampling_poly.geojson",
    workers: int = 4,
) -> None:
    in_dir = Path(pbf_dir)
    dst_dir = Path(out_dir)
    poly_path = Path(poly_geojson)
    dst_dir.mkdir(parents=True, exist_ok=True)

    pbf_files = sorted(in_dir.glob("*.osm.pbf"))
    if not pbf_files:
        raise FileNotFoundError(f"No .osm.pbf files found in {in_dir}")

    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(clip_one_pbf, pbf, poly_path, dst_dir): pbf
            for pbf in pbf_files
        }
        for fut in as_completed(futures):
            src = futures[fut]
            try:
                print(fut.result())
            except subprocess.CalledProcessError as exc:
                print(f"FAIL: {src.name} (exit code {exc.returncode})")


if __name__ == "__main__":
    clip_all_pbfs()