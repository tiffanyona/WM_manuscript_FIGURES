# -*- coding: utf-8 -*-
"""Source data for Fig. 1 (36 mice): one CSV per panel with the values that are plotted.
Writes to data/source_data/fig_1/. Does not modify any input file."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import DATA_DIR

OUT = Path(DATA_DIR) / 'source_data' / 'fig_1'
OUT.mkdir(parents=True, exist_ok=True)
IN = Path(DATA_DIR) / 'fig_1_behavior'
df = pd.read_csv(IN / 'panels_a-h_behavior_all_trials_36_animals.csv', index_col=0, low_memory=False)
XS = [0, 1, 3, 10]
DELAYS = [0.01, 1.0, 3.0, 10.0]

def ci95(x):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    return stats.sem(x) * stats.t.ppf(0.975, len(x) - 1)

def repeat_bias(d, g):
    n1 = d.loc[d.repeat_choice_side == 1].groupby(g)['valids'].count(); d1 = d.loc[d.vector_answer == 0].groupby(g)['valids'].count()
    n2 = d.loc[d.repeat_choice_side == 2].groupby(g)['valids'].count(); d2 = d.loc[d.vector_answer == 1].groupby(g)['valids'].count()
    return 0.5 * n1 / d1 + 0.5 * n2 / d2

# ---- mice table (inclusion information)
d10 = df[df.delay_times == 10]
mice = pd.DataFrame({'sessions': df.groupby('subject').session_name.nunique(),
                     'valid_trials': df.groupby('subject').size(),
                     'valid_trials_delay_10s': d10.groupby('subject').size(),
                     'n_trials_delay_10s_sessions': d10.groupby('subject').session_name.nunique()})
mice['in_fig2_model_panels'] = ~mice.index.isin(['N02', 'N04'])
mice.rename_axis('mouse').to_csv(OUT / 'mice_included.csv')

# ---- b: accuracy per mouse and delay
acc = df.groupby(['subject', 'delay_times'])['hit'].mean().unstack()
acc.columns = [f'accuracy_delay_{c:g}s' for c in acc.columns]
acc.rename_axis('mouse').to_csv(OUT / 'panel_b_accuracy_per_mouse_by_delay.csv')

# ---- c: mean +- 95% CI across mice
a = df.groupby(['subject', 'delay_times'])['hit'].mean().unstack()
c = pd.DataFrame({'delay_s': XS, 'n_mice': a.count().values, 'mean_accuracy': a.mean().values, 'ci95_halfwidth': [ci95(a[k]) for k in a.columns]})
sl = stats.linregress(XS, a.mean().values); c['regression_slope_of_means'] = sl.slope; c['regression_p_of_means'] = sl.pvalue
c.to_csv(OUT / 'panel_c_accuracy_mean_ci_by_delay.csv', index=False)

# ---- d, e: per mouse slope / lapse / accuracy
slope = a.apply(lambda r: np.polyfit(XS, r.values, 1)[0], axis=1)
lapse = 1 - a[0.01]
overall = df.groupby('subject')['hit'].mean()
acc10 = a[10.0]
de = pd.DataFrame({'accuracy_decay_slope_per_s': slope, 'lapse_rate': lapse, 'accuracy_delay_10s': acc10, 'accuracy_all_trials': overall})
de.rename_axis('mouse').to_csv(OUT / 'panels_d_e_h_per_mouse_slope_lapse_accuracy.csv')
rows = []
for name, x, y in [('d: slope vs accuracy at 10 s', slope, acc10), ('d (text): slope vs overall accuracy', slope, overall), ('e: lapse vs overall accuracy', lapse, overall)]:
    r = stats.linregress(x, y); rows.append({'test': name, 'R2': r.rvalue ** 2, 'p': r.pvalue, 'df': len(x) - 2})
# ---- f, g: repeating bias
rb = repeat_bias(df, ['subject', 'delay_times']).unstack()
rb.columns = [f'repeating_bias_delay_{c:g}s' for c in rb.columns]
rb.rename_axis('mouse').to_csv(OUT / 'panel_f_repeating_bias_per_mouse_by_delay.csv')
rbv = repeat_bias(df, ['subject', 'delay_times']).unstack()
g = pd.DataFrame({'delay_s': XS, 'n_mice': rbv.count().values, 'mean_repeating_bias': rbv.mean().values, 'ci95_halfwidth': [ci95(rbv[k]) for k in rbv.columns]})
sg = stats.linregress(XS, rbv.mean().values); g['regression_slope_of_means'] = sg.slope; g['regression_p_of_means'] = sg.pvalue
g.to_csv(OUT / 'panel_g_repeating_bias_mean_ci_by_delay.csv', index=False)
# ---- h: repeating bias at delay 0 vs lapse
rb0 = rbv[0.01]
h = pd.DataFrame({'lapse_rate': lapse, 'repeating_bias_delay_0': rb0}); h.rename_axis('mouse').to_csv(OUT / 'panel_h_lapse_vs_repeating_bias_per_mouse.csv')
r = stats.linregress(rb0, lapse); rows.append({'test': 'h: repeating bias (delay 0) vs lapse', 'R2': r.rvalue ** 2, 'p': r.pvalue, 'df': len(rb0) - 2})
# ANOVAs
fa = stats.f_oneway(*[a[k].dropna() for k in a.columns]); fr = stats.f_oneway(*[rbv[k].dropna() for k in rbv.columns])
rows += [{'test': 'ANOVA accuracy vs delay (between groups)', 'F': fa.statistic, 'p': fa.pvalue, 'df': f'3,{a.size - 4}'},
         {'test': 'ANOVA repeating bias vs delay (between groups)', 'F': fr.statistic, 'p': fr.pvalue, 'df': f'3,{rbv.size - 4}'},
         {'test': 'slope per mouse: mean +- SD (per s)', 'mean': slope.mean(), 'SD': slope.std()},
         {'test': 'lapse: mean +- SD', 'mean': lapse.mean(), 'SD': lapse.std()},
         {'test': 'repeating bias (all delays): mean +- SD', 'mean': repeat_bias(df, ['subject']).mean(), 'SD': repeat_bias(df, ['subject']).std()}]
pd.DataFrame(rows).to_csv(OUT / 'summary_statistics.csv', index=False)

# ---- i, j: autocorrelations (original per-animal files, 33 animals) and l-o: GLMM weights (48 animals)
for src, dst in [('panel_i_trial_outcome_autocorrelation_by_lag_per_animal.csv', 'panel_i_outcome_autocorrelation_per_mouse_by_lag.csv'),
                 ('panel_j_repeat_choice_autocorrelation_by_lag_per_animal.csv', 'panel_j_repeat_autocorrelation_per_mouse_by_lag.csv'),
                 ('panels_l-o_GLMM_stimulus_history_weights_per_animal.csv', 'panels_l_o_GLMM_weights_per_mouse.csv')]:
    pd.read_csv(IN / src, index_col=0).to_csv(OUT / dst)

(OUT / 'README.txt').write_text(
 "Source data for Fig. 1. Generated by code/fig_1_behavior/make_source_data_fig1.py from\n"
 "data/fig_1_behavior/panels_a-h_behavior_all_trials_36_animals.csv (36 mice).\n"
 "Panels b-h: values plotted (per mouse and group mean +- 95% CI, t distribution); summary_statistics.csv: test results for the text.\n"
 "mice_included.csv: sessions and valid-trial counts per mouse (4-delay protocol, random delays).\n"
 "Panels i-j (autocorrelations) and l-o (GLMM weights, 48 mice) are copies of the plotted input files.\n"
 "Mice N02 and N04 are in Fig. 1 but not in the Fig. 2 model panels (fewer than 7 sessions).\n", encoding='utf-8')
print(sorted(p.name for p in OUT.iterdir()))
