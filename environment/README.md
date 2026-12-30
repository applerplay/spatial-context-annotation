# Environments

All analyses ran under WSL (Ubuntu); GPU training used one NVIDIA RTX 4090. The spinal cord additions in `spinal_probes/` ran on CPUs only, in `spatial_diff` (see `spinal_probes/README.md`). The five conda environments were exported with `conda env export --no-builds`. The `prefix:` line, which only records the local install path, was removed.

| Environment | File | Used for | Key versions (from the exported files) |
|---|---|---|---|
| `spatial_diff` | `spatial_diff.yml` | All analyses except those listed separately below | Python 3.10.12, PyTorch 2.4.0+cu121, PyTorch Geometric 2.7.0 (pyg-lib 0.4.0, torch-cluster 1.6.3), scanpy 1.9.1, anndata 0.8.0, scikit-learn 1.2.0, scipy 1.15.3, pandas 1.5.2, numpy 1.26.4, timm 1.0.27, opencv-python 4.13.0.92, tifffile 2025.5.10, harmonypy 2.0.2 |
| `spagcn_env` | `spagcn_env.yml` | `16_dlpfc_spagcn.py` | Python 3.8.20, SpaGCN 1.2.7, PyTorch 2.4.1, scanpy 1.9.8, anndata 0.9.2, scikit-learn 1.3.2, louvain 0.8.2 |
| `scvi_env` | `scvi_env.yml` | `24_dlpfc_scanvi.py` | Python 3.11.16, scvi-tools 1.4.2, PyTorch 2.14.0, scanpy 1.11.5, anndata 0.12.19 |
| `fm_env` | `fm_env.yml` | `42_merfish_foundation_models.py` | Python 3.12.16, novae 1.1.3, PyTorch 2.15.0, PyTorch Geometric 2.8.1, scanpy 1.12, anndata 0.13.4 |
| `nf_env` | `nf_env.yml` | `41_merfish_nicheformer_embeddings.py` | Python 3.10.22, nicheformer 0.0.1 (theislab/nicheformer, reference commit 485cadbc), PyTorch 2.14.1, scanpy 1.11.5, anndata 0.11.4 |

To recreate an environment, run `conda env create -f environment/<name>.yml`. Some packages in the pip section may not install from PyPI as listed:
- In `spatial_diff`, the CUDA builds of PyTorch and the PyG extensions (`+cu121`, `+pt24cu121`) come from the PyTorch and PyG wheel indexes: https://download.pytorch.org/whl/cu121 and https://data.pyg.org/whl/torch-2.4.0+cu121.html.
- In `nf_env`, Nicheformer is installed from its GitHub repository rather than from PyPI.

If these entries fail, remove them from the file, create the environment, then install them by hand from the sources above.

**Known conflict in `spatial_diff.yml`.** The exported environment pins `numpy==1.26.4` together with `opencv-python==4.13.0.92`, whose package metadata requires `numpy>=2` on Python ≥ 3.9. The original environment ran with this combination (pip reports it with `pip check`; the wheel imports and runs with NumPy 1.26), but a resolver will refuse it. `spatial_diff.yml` is kept unchanged as the record of the environment that produced the results. For a new installation use `spatial_diff_reconstruct.yml`, identical except for `opencv-python==4.10.0.84`, which supports NumPy 1.26. OpenCV is used only to resize image patches (`cv2.resize(..., (224, 224), interpolation=cv2.INTER_AREA)`, in `12_dlpfc_features.py`, `32_kidney_main.py` and the provenance scripts). On 200 test patches (128 × 128 × 3, uint8; random and smooth images), OpenCV 4.10.0.84 and 4.13.0.92, both with NumPy 1.26.4, gave identical outputs (maximum absolute difference 0). The full reconstruction file has not been installed from scratch on a clean machine. Scripts that check the environment name (`08`, `10`, `39`, `47`) accept both `spatial_diff` and `spatial_diff_reconstruct`.
