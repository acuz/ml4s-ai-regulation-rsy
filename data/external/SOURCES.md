# External data

| File | Source URL | Downloaded | Licence | Used by |
|---|---|---|---|---|
| `oecd_stri/oecd_digital_stri_2014_2025.csv` | https://webfs-tad.oecd.org/files/TPD/oecd_digital_stri_2014_2025.csv (also OECD Data Explorer, dataflow `OECD.TAD.TPD/DSD_STRI@DF_STRI_DIGITAL`) | 10 Nov 2026, unchanged since | OECD terms, reuse similar to CC BY 4.0 | `scripts/tier2/index_and_stri.py` (external check of the Tier 2 index) |

OECD Digital Services Trade Restrictiveness Index, 129 countries, 2014-2025. Columns: `REF_AREA` (ISO3 country),
`MEASURE` (`STRI` = overall index; `CLAS1_6` to `CLAS1_10` = the five policy areas), `OBS_VALUE`
(0 = open, 1 = closed), `TIME_PERIOD` (year). The Tier 2 comparison uses `MEASURE=STRI`, latest year (2025).
Details: `data/README.md`, section 6. Cite as: OECD (2026), Digital Services Trade Restrictiveness Index.
