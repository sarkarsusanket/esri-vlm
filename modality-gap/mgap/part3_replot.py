"""Re-run only the plots + report stage of Part 3 from the saved sweep CSVs."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import common as C  # noqa: E402
import part3_common as P3  # noqa: E402
import part3_gap_scaling_eval as E  # noqa: E402

base = P3.p3_dir()
rows = pd.read_csv(base / "lambda_sweep.csv")
rows = rows.to_dict("records")
boot = pd.read_csv(base / "bootstrap_results.csv").to_dict("records")
best_lam = float(json.loads((base / "selected.json").read_text())["best_lambda"]) if (base / "selected.json").exists() else E.pick_best_lambda(rows)
d, d_info = E.fit_direction()

print(f"[replot] best_lam={best_lam}")
E.plots(d, d_info, rows, best_lam)
E.report(d_info, rows, best_lam, boot)
P3.save_json({"best_lambda": best_lam, "fit": d_info}, base / "selected.json")
P3.record(base, best_lambda=best_lam, n_benches=len(P3.ALL_BENCHES), stage="plots+report re-run")
print("[replot] done")
