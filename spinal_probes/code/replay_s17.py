"""Check S17 from archived results only. No model fits, archive edits, raw data or NPZ required.

Place this file in <repo>/spinal_probes/code/ and run python replay_s17.py,
or supply --addition <add-on folder> --base-results <main repo/results>.
Optional --out creates a new directory with the reconstructed tables.
Requirements: the trusted release scripts, Python, pandas, NumPy.
"""
from pathlib import Path
import argparse
import shutil
import subprocess
import sys
import tempfile

import pandas as pd


def table(path):
    return pd.read_csv(path, float_precision="round_trip", dtype={"mouse": str})


def compare(path, reference, keys):
    a, b = table(path), table(reference)
    for t in (a, b):
        if t.duplicated(keys).any():
            raise ValueError(f"Non-unique key in {path.name}")
    pd.testing.assert_frame_equal(
        a.sort_values(keys).reset_index(drop=True), b.sort_values(keys).reset_index(drop=True),
        rtol=0, atol=1e-12, check_dtype=False, check_exact=False)
    return len(a)


def run(work, script, *args):
    result = subprocess.run([sys.executable, "-X", "utf8", str(script), *map(str, args)],
                            cwd=work, capture_output=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(result.stdout[-1500:] + result.stderr[-2000:])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--addition", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--base-results", type=Path)
    parser.add_argument("--out", type=Path, help="New folder for verified outputs (optional)")
    args = parser.parse_args()
    add = args.addition.resolve()
    base = (args.base_results or add.parent / "results").resolve()
    if args.out and args.out.exists():
        parser.error("--out must be a new directory")
    code, splits, res = add / "code", add / "splits", add / "results"
    if not (base / "85_sc_persection_full_all_k8.csv").is_file():
        parser.error("Point --base-results to the results directory of the main repository")
    keys = ["analysis", "solution", "scope", "C", "contrast", "metric", "subset"]
    with tempfile.TemporaryDirectory(prefix="s17_") as tmp:
        w = Path(tmp)
        scratch = w / "posthoc" / "code"
        scratch.mkdir(parents=True)
        output = w / "verified"
        output.mkdir()
        # The panel A program writes beside itself, so execute a temporary copy.
        pa = scratch / "check_v45_posthoc.py"
        shutil.copyfile(code / pa.name, pa)
        run(w, pa, "--v45", base, "--lists", splits)
        for file, idx in [("v45_posthoc_summary.csv", ["subset", "contrast"]),
                          ("v45_qc_overlap_per_mouse.csv", ["mouse"])]:
            n = compare(scratch / file, res / "posthoc_v45" / file, idx)
            print(f"Panel A: {file}, {n} rows matched", flush=True)
            shutil.copyfile(scratch / file, output / file)
        total = 0
        for scheme in ("M", "Q", "G"):
            # Withhold prior summaries as well as log probabilities.
            shutil.copytree(res / scheme, w / scheme,
                            ignore=shutil.ignore_patterns("summary*", "*.npz"))
            params = ["--res", w / scheme, "--splits", splits, "--scheme", scheme, "--boot", "10000"]
            if scheme == "Q":
                params += ["--m_res", w / "M"]
            run(w, code / "summarize_v4a2.py", *params)
            file = "summary_contrasts.csv"
            n = compare(w / scheme / file, res / scheme / file, keys)
            print(f"Panels B/C: {scheme}, {n} rows matched", flush=True)
            total += n
            shutil.copyfile(w / scheme / file, output / f"{scheme}_{file}")
        if total != 1489:
            raise ValueError(f"Unexpected contrast count: {total}")
        if args.out:
            shutil.copytree(output, args.out)
        print(f"PASS: panel A and {total} contrast rows from archived inputs. No training performed.")


if __name__ == "__main__":
    main()
