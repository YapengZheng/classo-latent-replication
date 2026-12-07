# Data

No data file is kept in this repository. Everything in this folder except this file is ignored by
git.

Banerjee, A., A. G. Chandrasekhar, E. Duflo and M. O. Jackson (2013), "The Diffusion of
Microfinance", *Science* 341, 1236498. Replication data: Harvard Dataverse,
<https://doi.org/10.7910/DVN/U3BIHX>, file `datav4.0.zip`, licence CC0 1.0.

| File | Bytes | SHA256 |
|---|---|---|
| `datav4.0.zip` | 16,037,457 | `f79fe1fee323fe868eb6a666fe651bbbc51e97241733113a1f2f2c2838398433` |

1. Download `datav4.0.zip` from the DOI above and register it (run from the repository root):

   ```
   python -I applications/savings/download_data.py --from-file <path to datav4.0.zip>
   python -I applications/savings/download_data.py --verify
   ```

   The archive is copied to `data/savings/raw/` only if its size and checksums match. It is never
   unpacked and nothing in it is executed. `--download` fetches the same file from M. Jackson's
   page instead.
2. Build the two analysis files, `data/savings/nodes.csv` (one row per individual) and
   `data/savings/edges.csv` (one row per directed link):

   ```
   python -I applications/savings/prepare_data.py
   ```

The full mode of the notebook runs these steps, and `prepare_types.py` for Appendix D. The quick
mode needs none of these files.

The Add Health data are restricted-use and cannot be shared (`applications/addhealth/DATA.md`).
