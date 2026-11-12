# Data

`li200.npz` and `li100.npz` contain processed subsets of two separate public Li|LLZO|Li stripping experiments under 0.07 MPa. Li200 contains 5,798 complete scans at 200 µA cm⁻² and is used for training; Li100 contains 13,419 scans at 100 µA cm⁻² and is used for sequential evaluation.

| Array | Meaning |
|---|---|
| `frequency_hz` | 18 measured frequencies within 10 Hz–10 kHz |
| `impedance` | Scan × frequency × component; components are Re(Z) and −Im(Z), in Ω |
| `scan_id` | Original complete-sweep identifier |
| `time_h` | Sweep completion time relative to the first sweep start, in hours |
| `charge_mAh_cm2` | Charge passed per electrode area during stripping |
| `pore_reference_um` | Dilatometry-derived equivalent pore-thickness change; Li100 retains references only on the evaluation grid |
| `evaluation_index` | Zero-based indices of the final complete scan in each 30 min interval |
| `evaluation_time_h` | Completion times of those scans, in hours |
| `evaluation_charge_mAh_cm2` | Corresponding charge values |
| `evaluation_reference_um` | Physical references at those grid times |

The equivalent pore-thickness change is `4.85 × Q − (h0 − h)`, in µm. Here, Q is charge passed per unit area from the first sweep start, in mAh cm⁻²; 4.85 converts it to the equivalent lithium thickness removed. The baseline height h0 is the median over the 300 s before the first sweep start, and h is the trailing 30 s mean at sweep completion. GEIS and dilatometry were aligned by UTC timestamps. Physical-reference windows required ≥90% sample coverage and gaps ≤0.144 s. Missing references were retained without interpolation.

NaN marks unavailable or omitted references. Li200 retains the physical references needed to construct 5,423 rate labels. Li100 retains 499 valid references for sparse updates and scoring. Spectral preprocessing and Li100 estimation operate on individual scans, producing 13,394 estimates from the first grid time. The 30 min grid selects reference times for Li200 validation and Li100 updates and scoring.

## Attribution

Data by Thomas A. Schall: *Operando Dilatometry and GEIS Data for Symmetric Li|LLZO|Li, Na|NZSP|Na, and K|KBA|K Cells* (2026), [doi:10.22029/jlupub-21088](https://doi.org/10.22029/jlupub-21088), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The subsets derive from `Li_LLZO_Li_100uAcm-2_GEIS_sanitized_raw.txt`, `Li_LLZO_Li_200uAcm-2_GEIS_sanitized_raw.txt` and their corresponding `ECD4_dilatometer_standardized_raw.csv` files. Changes comprise frequency and column selection, time alignment, physical-reference calculation, and conversion to compressed NumPy arrays.
