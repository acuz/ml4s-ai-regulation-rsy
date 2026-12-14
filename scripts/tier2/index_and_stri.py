"""Tier 2 index per jurisdiction (codebook `aggregation`) + external comparison with the OECD Digital STRI.

Step 1 (always): from a scores file in the shared format, compute
    instrument x dimension  ->  jurisdiction x dimension  ->  index per jurisdiction
exactly as written in docs/tier2/codebook.yaml (`aggregation`):
    * per instrument x dimension and axis: max over RELEVANT provisions (none relevant -> 0)
    * law-level backstop: a cell with strength >= 2 gets at least the law's general_enforcement
    * score = (S + B + E) / 9
    * binding weight: binding 1, proposal 0.5, soft 0.5, not normative 0
    * jurisdiction x dimension = max over the jurisdiction's instruments of score x weight
    * Italy reported twice: national texts only, and max(Italy, EU)
    * index = mean over the 11 dimensions; per-axis indices too
    * International = reference row, not ranked

Step 2 (optional, --stri): Spearman correlation between our index and the OECD Digital STRI
(higher STRI = more restrictive). Post-hoc external check, not one of V1-V13.

Usage
    python scripts/tier2/index_and_stri.py \
        --scores results/tier2/method_runs/rules/scores_rules.csv \
        --provisions data/processed/tier2/provisions_v3/provisions.csv \
        --codebook docs/tier2/codebook.yaml \
        --out results/tier2/method_runs/index/rules --method rules \
        [--stri data/external/oecd_stri/oecd_digital_stri_2014_2025.csv --stri-country-col REF_AREA
         --stri-value-col OBS_VALUE --stri-year-col TIME_PERIOD --stri-filter "MEASURE=STRI"]
    python scripts/tier2/index_and_stri.py --inspect-stri data/external/oecd_stri    # look at the STRI files

Never overwrites: --out must not exist. No random choice (no seed).

Inputs:  --scores (shared score format), --provisions (provision_id -> instrument_id),
         --codebook (default docs/tier2/codebook.yaml), optionally --stri (OECD Digital STRI table)
Outputs: <out>/instrument_dimension.csv, <out>/results.csv (jurisdiction x dimension), <out>/index.csv,
         <out>/index_heatmap.png, <out>/index_bar.png; with --stri also <out>/stri_comparison.csv,
         <out>/stri_summary.txt and <out>/stri_scatter.png (if at least 3 jurisdictions have a STRI value)
Seed:    not random
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DIMS = [f'D{i:02d}' for i in range(1, 12)]
AXES = ['strength', 'breadth', 'enforcement']
# jurisdiction (codebook) -> ISO3 codes used for the STRI comparison
EU27 = ['AUT', 'BEL', 'BGR', 'HRV', 'CYP', 'CZE', 'DNK', 'EST', 'FIN', 'FRA', 'DEU', 'GRC', 'HUN', 'IRL', 'ITA',
        'LVA', 'LTU', 'LUX', 'MLT', 'NLD', 'POL', 'PRT', 'ROU', 'SVK', 'SVN', 'ESP', 'SWE']
ISO = {'US': ['USA'], 'US-Texas': ['USA'], 'Brazil': ['BRA'], 'Italy': ['ITA'], 'China': ['CHN'],
       'Japan': ['JPN'], 'Korea': ['KOR'], 'EU': EU27}


# ---------------------------------------------------------------- inspection
def inspect_stri(folder):
    """Print the head and the low-cardinality columns of every table in `folder` (to choose the columns)."""
    for p in sorted(Path(folder).rglob('*')):
        if p.suffix.lower() in ('.csv', '.xlsx', '.xls'):
            d = pd.read_csv(p, nrows=2000) if p.suffix.lower() == '.csv' else pd.read_excel(p, nrows=2000)
            print(f'\n=== {p}  ({d.shape[1]} columns)')
            print(d.head(5).to_string()[:2000])
            for c in d.columns:
                if d[c].dtype == object and d[c].nunique() <= 30:
                    print(f'  {c}: {sorted(map(str, d[c].dropna().unique()))[:30]}')
        elif p.suffix.lower() in ('.md', '.txt'):
            print(f'\n=== {p}\n' + p.read_text(errors='ignore')[:1500])


# ---------------------------------------------------------------- index
def instrument_dimension(scores, prov, inst, bw, method):
    """Instrument x dimension table: max per axis over relevant provisions, score / 9, binding-weighted."""
    s = scores.copy()
    if 'instrument_id' not in s:
        s = s.merge(prov[['provision_id', 'instrument_id']].drop_duplicates(), on='provision_id', how='left')
    if s['instrument_id'].isna().any():
        sys.exit('some provision_id have no instrument_id')
    s['relevant'] = s['relevant'].astype(str).str.lower().isin(['true', '1', 'yes'])
    rel = s[s.relevant]
    # every instrument x dimension appears, so a dimension with no relevant provision scores 0 (not missing)
    full = pd.MultiIndex.from_product([sorted(inst), DIMS], names=['instrument_id', 'dimension']).to_frame(index=False)
    agg = rel.groupby(['instrument_id', 'dimension']).agg(
        strength=('strength', 'max'), breadth=('breadth', 'max'), enforcement=('enforcement', 'max'),
        n_relevant=('provision_id', 'size'), mean_strength=('strength', 'mean')).reset_index()
    idim = full.merge(agg, on=['instrument_id', 'dimension'], how='left')
    idim[AXES + ['n_relevant']] = idim[AXES + ['n_relevant']].fillna(0).astype(int)
    # law-level backstop applied at aggregation (codebook enforcement.law_level_backstop): a cell with a binding
    # duty (strength >= 2) gets at least the law's general enforcement; same table for methods that already
    # applied it per provision (max of max)
    law = idim.instrument_id.map(lambda i: int(inst[i]['general_enforcement']))
    idim['enforcement'] = np.where(idim.strength >= 2, np.maximum(idim.enforcement, law), idim.enforcement)
    idim['score'] = idim[AXES].sum(axis=1) / 9
    idim['jurisdiction'] = idim.instrument_id.map(lambda i: inst[i]['jurisdiction'])
    idim['binding'] = idim.instrument_id.map(lambda i: inst[i]['binding'])
    idim['binding_weight'] = idim.binding.map(bw)
    idim['weighted_score'] = idim.score * idim.binding_weight
    for a in AXES:
        idim[f'w_{a}'] = idim[a] / 3 * idim.binding_weight
    idim['method'] = method
    return idim


def jurisdiction_rows(df, name, method):
    """Jurisdiction x dimension rows: max over the jurisdiction's instruments of the weighted scores."""
    rows = []
    for d in DIMS:
        g = df[df.dimension == d]
        top = g.loc[g.weighted_score.idxmax()] if len(g) else None
        rows.append({'jurisdiction': name, 'dimension': d,
                     'score': g.weighted_score.max() if len(g) else 0.0,
                     'strength': g.w_strength.max(), 'breadth': g.w_breadth.max(),
                     'enforcement': g.w_enforcement.max(),
                     'n_provisions': int(g.n_relevant.sum()),
                     'top_instrument': top.instrument_id if top is not None and top.weighted_score > 0 else '',
                     'method': method})
    return rows


def jurisdiction_index(res):
    """Index per jurisdiction = mean over the 11 dimensions; rank without International and Italy+EU."""
    idx = res.groupby('jurisdiction')[['score', 'strength', 'breadth', 'enforcement']].mean()
    idx.columns = ['index', 'index_strength', 'index_breadth', 'index_enforcement']
    idx['reference_row'] = idx.index == 'International'
    # Ties (same index up to float noise) keep the alphabetical order of groupby: round, then stable sort.
    key = idx['index'].round(12)
    ranked = idx[~idx.reference_row & (idx.index != 'Italy+EU')]
    ranked = ranked.loc[key[ranked.index].sort_values(ascending=False, kind='mergesort').index]
    idx['rank'] = idx.index.map(lambda j: int(ranked.index.get_loc(j)) + 1 if j in ranked.index else np.nan)
    return idx.loc[key.sort_values(ascending=False, kind='mergesort').index]


def compute_index(scores, prov, cb, method):
    """The three tables: instrument x dimension, jurisdiction x dimension, index per jurisdiction."""
    inst = {i['id']: i for i in cb['instruments']}
    idim = instrument_dimension(scores, prov, inst, cb['aggregation']['binding_weight'], method)
    rows = []
    for j in sorted(idim.jurisdiction.unique()):
        rows += jurisdiction_rows(idim[idim.jurisdiction == j], j, method)
    # Italy also reported with the EU instruments, since EU law applies in Italy
    rows += jurisdiction_rows(idim[idim.jurisdiction.isin(['Italy', 'EU'])], 'Italy+EU', method)
    res = pd.DataFrame(rows)
    return idim, res, jurisdiction_index(res)


# ---------------------------------------------------------------- STRI
def read_stri(a):
    """STRI value per ISO3 country, after the --stri-filter filters and the chosen (or latest) year."""
    p = Path(a.stri)
    d = pd.read_csv(p) if p.suffix.lower() == '.csv' else pd.read_excel(p)
    for f in a.stri_filter or []:
        col, val = f.split('=', 1)
        d = d[d[col].astype(str) == val]
    if a.stri_year_col:
        year = a.stri_year or d[a.stri_year_col].max()
        d = d[d[a.stri_year_col].astype(str) == str(year)]
    d = d[[a.stri_country_col, a.stri_value_col]].dropna()
    d[a.stri_value_col] = pd.to_numeric(d[a.stri_value_col], errors='coerce')
    return d.groupby(a.stri_country_col)[a.stri_value_col].mean()


def stri_table(idx, v):
    """Our index next to the STRI for each jurisdiction that has ISO codes (EU = mean of member states)."""
    rows = []
    for j, codes in ISO.items():
        if j not in idx.index:
            continue
        have = [c for c in codes if c in v.index]
        rows.append({'jurisdiction': j, 'our_index': idx.loc[j, 'index'],
                     'stri': v[have].mean() if have else np.nan,
                     'stri_countries': ','.join(have), 'n_countries': len(have)})
    return pd.DataFrame(rows)


def correlation_lines(cmp):
    """Spearman and Kendall, with and without US-Texas (Texas has no STRI of its own: it reuses USA)."""
    from scipy.stats import kendalltau, spearmanr
    lines = []
    for label, sub in [('all jurisdictions (US and Texas both use USA)', cmp),
                       ('without US-Texas', cmp[cmp.jurisdiction != 'US-Texas'])]:
        sub = sub.dropna(subset=['stri'])
        if len(sub) >= 4:
            rho, pr = spearmanr(sub.our_index, sub.stri)
            tau, pt = kendalltau(sub.our_index, sub.stri)
            lines.append(f'{label}: n={len(sub)}  Spearman rho={rho:.2f} (p={pr:.2f})  Kendall tau={tau:.2f} (p={pt:.2f})')
        else:
            lines.append(f'{label}: n={len(sub)} - too few jurisdictions with a STRI value')
    return lines


def shown_path(path) -> str:
    """The path as written in the outputs: relative to the repository when inside it (same text on every machine)."""
    p = Path(path).resolve()
    repo = Path(__file__).resolve().parents[2]
    return p.relative_to(repo).as_posix() if p.is_relative_to(repo) else str(path)


def stri_compare(idx, a, out):
    """Write stri_comparison.csv and stri_summary.txt; return the comparison table."""
    cmp = stri_table(idx, read_stri(a))
    cmp.to_csv(out / 'stri_comparison.csv', index=False)
    txt = ('OECD Digital STRI vs Tier 2 index (post-hoc external check, not part of V1-V13)\n'
           f'STRI file: {shown_path(a.stri)}; value column: {a.stri_value_col}; filters: {a.stri_filter}; '
           f'year: {a.stri_year or "latest"}\nEU = mean over the EU member states present in the file.\n'
           + '\n'.join(correlation_lines(cmp)) +
           '\nCaveat: the Digital STRI measures regulatory restrictions on digitally enabled services trade, '
           'not AI regulation; with 6-8 jurisdictions a correlation is only indicative.\n')
    (out / 'stri_summary.txt').write_text(txt)
    print(cmp.to_string(index=False)); print(txt)
    return cmp


# ---------------------------------------------------------------- plots
def plot_heatmap(plt, res, order, out):
    """Jurisdiction x dimension weighted score, one cell per pair."""
    piv = res.pivot(index='jurisdiction', columns='dimension', values='score').loc[order, DIMS]
    fig, ax = plt.subplots(figsize=(9, 0.45 * len(order) + 1))
    im = ax.imshow(piv.values, cmap='Blues', vmin=0, vmax=1)
    for i in range(piv.shape[0]):
        for k in range(piv.shape[1]):
            ax.text(k, i, f'{piv.values[i, k]:.2f}', ha='center', va='center', fontsize=7,
                    color='white' if piv.values[i, k] > 0.6 else '#16222E')
    ax.set_xticks(range(11), DIMS); ax.set_yticks(range(len(order)), order)
    fig.colorbar(im, ax=ax, fraction=0.03); ax.set_title('Jurisdiction x dimension score (weighted)')
    plt.savefig(out / 'index_heatmap.png', dpi=200, bbox_inches='tight'); plt.close()


def plot_bar(plt, idx, order, out):
    """Index per jurisdiction; International in grey since it is a reference, not ranked."""
    fig, ax = plt.subplots(figsize=(7, 3.2))
    d = idx.loc[order, 'index']
    ax.barh(range(len(d)), d.values, color=['#B5B3AD' if j == 'International' else '#1C4587' for j in d.index])
    ax.set_yticks(range(len(d)), d.index); ax.invert_yaxis(); ax.set_xlabel('index (mean over 11 dimensions)')
    for i, v in enumerate(d.values):
        ax.text(v + 0.005, i, f'{v:.2f}', va='center', fontsize=8)
    plt.savefig(out / 'index_bar.png', dpi=200, bbox_inches='tight'); plt.close()


def plot_scatter(plt, cmp, out):
    """Our index against the STRI, one labelled point per jurisdiction."""
    c = cmp.dropna(subset=['stri'])
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.scatter(c.stri, c.our_index, color='#1C4587')
    for _, r in c.iterrows():
        ax.annotate(r.jurisdiction, (r.stri, r.our_index), fontsize=8, xytext=(3, 3), textcoords='offset points')
    ax.set_xlabel('OECD Digital STRI (higher = more restrictive)'); ax.set_ylabel('Tier 2 index')
    plt.savefig(out / 'stri_scatter.png', dpi=200, bbox_inches='tight'); plt.close()


def plots(idx, res, out, cmp=None):
    """index_heatmap.png, index_bar.png and, with a STRI comparison, stri_scatter.png."""
    import matplotlib
    matplotlib.use('Agg')  # files only, no display (also works on a cluster)
    import matplotlib.pyplot as plt
    order = [j for j in idx.index if j not in ('Italy+EU',)]
    plot_heatmap(plt, res, order, out)
    plot_bar(plt, idx, order, out)
    if cmp is not None and cmp.stri.notna().sum() >= 3:
        plot_scatter(plt, cmp, out)


# ---------------------------------------------------------------- main
def parse_args():
    """Command-line arguments (interface unchanged since the first version)."""
    ap = argparse.ArgumentParser()
    ap.add_argument('--inspect-stri')
    ap.add_argument('--scores'); ap.add_argument('--provisions'); ap.add_argument('--codebook', default='docs/tier2/codebook.yaml')
    ap.add_argument('--out'); ap.add_argument('--method', default='rules')
    ap.add_argument('--stri'); ap.add_argument('--stri-country-col'); ap.add_argument('--stri-value-col')
    ap.add_argument('--stri-year-col'); ap.add_argument('--stri-year'); ap.add_argument('--stri-filter', action='append')
    return ap.parse_args()


def main():
    """Compute and write the index (and the STRI comparison); refuse an existing --out."""
    a = parse_args()
    if a.inspect_stri:
        inspect_stri(a.inspect_stri); return
    out = Path(a.out)
    if out.exists():
        sys.exit(f'{out} exists: choose a new folder (results are never overwritten)')
    out.mkdir(parents=True)
    cb = yaml.safe_load(open(a.codebook))
    scores = pd.read_csv(a.scores)
    prov = pd.read_csv(a.provisions, usecols=lambda c: c in ('provision_id', 'instrument_id', 'jurisdiction'))
    idim, res, idx = compute_index(scores, prov, cb, a.method)
    idim.to_csv(out / 'instrument_dimension.csv', index=False)
    res.to_csv(out / 'results.csv', index=False)
    idx.to_csv(out / 'index.csv')
    print(idx.round(3).to_string())
    cmp = stri_compare(idx, a, out) if a.stri else None
    plots(idx, res, out, cmp)
    print('written to', out)


if __name__ == '__main__':
    main()
