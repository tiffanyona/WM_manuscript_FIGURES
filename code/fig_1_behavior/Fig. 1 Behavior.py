# -*- coding: utf-8 -*-
"""
Created on Wed Dec 28 11:51:57 2022

@author: Tiffany
"""

COLORLEFT = 'teal'
COLORRIGHT = '#FF8D3F'

# import statsmodels.api as sm

from scipy import stats

from scipy.optimize import curve_fit
import os
import warnings
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
# SVG export: keep text as editable text and use unique ids so panels paste cleanly into other SVGs
plt.rcParams['svg.fonttype'] = 'none'; plt.rcParams['svg.hashsalt'] = 'fig1_behavior'
warnings.filterwarnings('ignore', 'Attempting to set identical low and high xlims')
warnings.filterwarnings('ignore', 'FigureCanvasAgg is non-interactive')
import matplotlib.gridspec as gridspec

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import ROOT, FIGURES_OUT, DATA_DIR
sys.path.insert(0, str(ROOT / 'src'))
from functions import add_stat_annotation, repeat_reward_side, exp_decay

def ci95_t(groupby_obj):
    """Half-width of the 95% CI of the mean (t distribution) for a pandas groupby on a single column."""
    n = groupby_obj.count()
    return (groupby_obj.sem() * stats.t.ppf(0.975, n - 1)).values

def ci95_bootstrap(corr, n_iter=1000, seed=0):
    """95% bootstrap CI (2.5-97.5 percentiles) of the mean across columns (animals) for every row (lag)."""
    rng = np.random.default_rng(seed)
    lo, up = [], []
    for _, row in corr.iterrows():
        v = row.dropna().to_numpy()
        m = [rng.choice(v, size=len(v), replace=True).mean() for _ in range(n_iter)]
        lo.append(np.percentile(m, 2.5)); up.append(np.percentile(m, 97.5))
    return np.array(lo), np.array(up)

# Violin box style
BOXPROPS = dict(zorder=4, linewidth=0, edgecolor='none', facecolor='#262626')
MEANPROPS = dict(marker='o', markerfacecolor='white', markeredgecolor='none', markersize=1.8, zorder=6)

# Per-animal lines in Greys (panels b, f)
def greys(n):
    return list(sns.color_palette('Greys', n_colors=n + 4)[3:-1])

path = str(DATA_DIR) + '/fig_1_behavior/'
save_path = str(FIGURES_OUT) + '/fig_1_behavior/'
Path(save_path).mkdir(parents=True, exist_ok=True)

os.chdir(path)

sns.set_context('paper', rc={'axes.labelsize': 7,
                            'lines.linewidth': 1.3,
                            'lines.markersize': 3,
                            'legend.fontsize': 7,
                            'xtick.major.size': 1,
                            'xtick.labelsize': 6,
                            'ytick.major.size': 1,
                            'ytick.labelsize': 6,
                            'xtick.major.pad': 0,
                            'ytick.major.pad': 0,
                            'xlabel.labelpad': -10})
cm = 1/2.54

# Create a figure with 6 subplots using a GridSpec
fig = plt.figure(figsize=(17*cm, 15*cm))
gs = gridspec.GridSpec(nrows=4, ncols=8, figure=fig)

# Create the subplots
a = fig.add_subplot(gs[0, 2:4])
a2 = fig.add_subplot(gs[0, 4:6])
b = fig.add_subplot(gs[0, 6:8])
b2 = fig.add_subplot(gs[1, 0:2])
c = fig.add_subplot(gs[1, 2:4])
c2 = fig.add_subplot(gs[1, 4:6])
# d = fig.add_subplot(gs[1, 3:5])  # span 2 rows and 2 columns
d = fig.add_subplot(gs[1, 6:8])  # span 2 rows and 1 column
e = fig.add_subplot(gs[3, 0:2])
f = fig.add_subplot(gs[3, 2:4])
g = fig.add_subplot(gs[3, 4:6])
h = fig.add_subplot(gs[3, 6:8])

i = fig.add_subplot(gs[2, 0:2])
j = fig.add_subplot(gs[2, 2:4])

fig.text(0.01, 1, 'a', fontsize=10, fontweight='bold', va='top')
fig.text(0.25, 1, 'b', fontsize=10, fontweight='bold', va='top')
fig.text(0.5, 1, 'c', fontsize=10, fontweight='bold', va='top')
fig.text(0.75, 1, 'd', fontsize=10, fontweight='bold', va='top')
fig.text(0.01, 0.75, 'e', fontsize=10, fontweight='bold', va='top')
fig.text(0.25, 0.75, 'f', fontsize=10, fontweight='bold', va='top')
fig.text(0.5, 0.75, 'g', fontsize=10, fontweight='bold', va='top')
fig.text(0.75, 0.75, 'h', fontsize=10, fontweight='bold', va='top')

fig.text(0.01, 0.5, 'i', fontsize=10, fontweight='bold', va='top')
fig.text(0.25, 0.5, 'j', fontsize=10, fontweight='bold', va='top')
fig.text(0.5, 0.5, 'k', fontsize=10, fontweight='bold', va='top')
# fig.text(0.75, 0.5, 'j', fontsize=10, fontweight='bold', va='top')

fig.text(0.01, 0.25, 'l', fontsize=10, fontweight='bold', va='top')
fig.text(0.25, 0.25, 'm', fontsize=10, fontweight='bold', va='top')
fig.text(0.5, 0.25, 'n', fontsize=10, fontweight='bold', va='top')
fig.text(0.75, 0.25, 'o', fontsize=10, fontweight='bold', va='top')

# #############################################################################################
# Panels B-C
# #############################################################################################

# 36 mice: original 34 + E21 + N11 (alternatives: _all_animals, _34_animals, _37_animals)
file_name = 'panels_a-h_behavior_all_trials_36_animals'
df = pd.read_csv(path+file_name+'.csv', index_col=0, low_memory=False)

df_results = pd.DataFrame()
df_results['hit'] = df.groupby(['subject','delay_times'])['hit'].mean()
df_results.reset_index(inplace=True)

panel=a
palette = sns.color_palette(['black'], len(df.subject.unique()))
sns.lineplot(x='delay_times',y='hit',hue='subject',data=df_results, marker='', palette = greys(len(df.subject.unique())), ax=panel, legend=False, linewidth=0.8, err_style=None)

panel.set_ylim(0.45,1)
panel.hlines(xmin=0, xmax=10, y=0.5, color='black', linestyles=':')
panel.set_ylabel('Accuracy')
panel.set_xlabel('Delay (s)')
panel.text(x=0,y=0.55, s='N: ' + str(len(df_results.subject.unique())), fontsize=5)
panel.locator_params(nbins=4)
sns.despine(ax=panel)

panel=a2
xaxis=[0,1,3,10]
fit = np.polyfit(xaxis,np.array(df_results.groupby('delay_times')['hit'].mean()),1)
fit_fn = np.poly1d(fit)
panel.plot(xaxis,np.array(df_results.groupby('delay_times')['hit'].mean()), 'k.', xaxis, fit_fn(xaxis),'k')
panel.errorbar(xaxis,np.array(df_results.groupby('delay_times')['hit'].mean()),yerr=ci95_t(df_results.groupby('delay_times')['hit']), markersize=1, fmt='o',ecolor='grey',color='black', capsize=2)
panel.set_ylim(0.45,1)
panel.hlines(xmin=0, xmax=10, y=0.5, color='black', linestyles=':')
panel.set_xlabel('Delay (s)')
panel.set_ylabel('Accuracy')

slope, intercept, r_value, p_value, std_err = stats.linregress(xaxis,df_results.groupby('delay_times')['hit'].mean())
print('Fig 1 stats (panel):', ('Slope= '+str(round(slope,3))+'\nP= '+ str(round(p_value,3))).replace(chr(10), ' '))  # was a text label in the panel
panel.locator_params(nbins=4)

group1 = df.loc[df.delay_times == 0.01].groupby('subject')['hit'].mean()
group2 = df.loc[df.delay_times == 1].groupby('subject')['hit'].mean()
group3 = df.loc[df.delay_times == 3].groupby('subject')['hit'].mean()
group4 = df.loc[df.delay_times == 10].groupby('subject')['hit'].mean()

f_statistic, p_value = stats.f_oneway(group1, group2, group3, group4)
sns.despine(ax=panel)

# slope_list = []
# for animal in df_results.subject.unique():
#     values = df_results.loc[df_results.subject == animal]['hit'].values
#     slope, intercept, r_value, p_value, std_err = stats.linregress(xaxis,values)
#     slope_list.append(slope)

# ----------------------------------------------------------------------------------------


# #############################################################################################
# Panel D
# #############################################################################################

df_temp=pd.DataFrame()
df_cumulative = pd.DataFrame()

for animal in df.subject.unique():
    fit = np.polyfit([0,1,3,10],np.array(df.loc[(df['subject'] == animal)].groupby('delay_times')['hit'].mean()),1)
    fit_fn = np.poly1d(fit)
    df_temp = pd.DataFrame({'subject': [animal], 'slope': [fit[0]]})
    df_cumulative = pd.concat([df_cumulative,df_temp],sort=True)

df_results = pd.DataFrame()
df_results['slope'] = df_cumulative.groupby(['subject'])['slope'].mean()
df_results['accuracy'] = df.loc[df.delay_times == 10].groupby(['subject'])['hit'].mean()
df_results.reset_index(inplace=True)

palette = sns.color_palette(['black'], len(df.subject.unique()))
sns.regplot(x="slope", y="accuracy",data=df_results, ax=b, color='black',marker='', line_kws=dict(linewidth=1.3))
sns.scatterplot(x="slope", y="accuracy", hue='subject',data=df_results, palette=palette,ax=b,legend=False)
b.set_xlabel('Rate of Accuracy decay (($s^-1$)')
b.set_ylabel('Accuracy')
b.set_ylim(0.5,1)
b.set_xlim(-0.02,0)
b.locator_params(nbins=3)
slope, intercept, r_value, p_value, std_err = stats.linregress(x = np.array(df_results['slope']), y = np.array(df_results['accuracy']))
print('Fig 1 stats (b):', ('R='+ str(round(r_value**2,3))+'\nP= '+ str(round(p_value,3))).replace(chr(10), ' '))  # was a text label in the panel
sns.despine(ax=b)

# ----------------------------------------------------------------------------------------------------------------


# #############################################################################################
# Panel E
# #############################################################################################

df_results = pd.DataFrame()
# df_results['repeat_choice'] = df.loc[df['presented_delays']=='0.01,1.0,3.0,10.0'].groupby(['subject'])['repeat_choice'].mean()
df_results['acc0'] = df.loc[(df['delay_times']==0.01)].groupby(['subject'])['hit'].mean()
df_results['lapse'] = 1 - df_results['acc0']
df_results['accuracy'] = df.groupby(['subject'])['hit'].mean()
df_results.reset_index(inplace=True)

palette = sns.color_palette(['black'], len(df.subject.unique()))
sns.regplot(x="lapse", y="accuracy", data=df_results, color='black',ci=95,ax=b2,marker='.', line_kws=dict(linewidth=1.3))
sns.scatterplot(x="lapse", y="accuracy", hue='subject',data=df_results, palette=palette, ax=b2,legend=False)

b2.set_ylabel('Accuracy')
b2.set_xlabel('Lapse rate')
b2.set_ylim(0.6,1)
# b2.set_xlim(0.6,1)
slope, intercept, r_value, p_value, std_err = stats.linregress(x = np.array(df_results['lapse']), y = np.array(df_results['accuracy']))
plt.locator_params(nbins=3)
print('Fig 1 stats (b2):', ('R= '+ str(round(r_value**2,3))+'\nP= '+ str(round(p_value,3))).replace(chr(10), ' '))  # was a text label in the panel
sns.despine(ax=b2)

# ----------------------------------------------------------------------------------------------------------------


# #############################################################################################
# Panels F-G
# #############################################################################################

groupings=['subject','delay_times']
df_results = pd.DataFrame()
df_results['repeat_choice'] = 0.5* df.loc[(df['repeat_choice_side']==1)].groupby(groupings)['valids'].count()/df.loc[(df.vector_answer == 0)].groupby(groupings)['valids'].count() + 0.5*df.loc[(df['repeat_choice_side']==2)].groupby(groupings)['valids'].count()/df.loc[(df.vector_answer == 1)].groupby(groupings)['valids'].count()
# df_results['repeat_choice'] =df.loc[(df['presented_delays']==presented_delay)].groupby(groupings)['repeat_choice'].mean()
df_results.reset_index(inplace=True)

palette = sns.color_palette(['black'], len(df.subject.unique()))
sns.lineplot(x='delay_times',y='repeat_choice',hue='subject',data=df_results, legend=False, marker='', palette = greys(len(df.subject.unique())), linewidth=0.8, ax=c, err_style=None)
c.set_ylim(0.4,0.8)
c.set_ylabel('Repeating bias')
c2.set_ylabel('Repeating bias')
c2.set_xlabel('Delay (s)')
c.set_xlabel('Delay (s)')
c.hlines(y=0.5,xmin=0,xmax=10,color='black',linestyle=':')
sns.despine(ax=c)

# Panel g: mean across animals with 95% CI (t)
_mean = np.array(df_results.groupby('delay_times')['repeat_choice'].mean())
fit = np.polyfit(xaxis, _mean, 1)
fit_fn = np.poly1d(fit)

c2.plot(xaxis, _mean, 'k.', xaxis, fit_fn(xaxis), 'k')
c2.hlines(y=0.5,xmin=0,xmax=10, color='black',linestyle=':')
c2.errorbar(xaxis, _mean, yerr=ci95_t(df_results.groupby('delay_times')['repeat_choice']), fmt='.', markersize= 1, ecolor='grey',color='black', capsize=2)
#Print the slopes
slope, intercept, r_value, p_value, std_err = stats.linregress(x = xaxis, y = _mean)
print('Fig 1 stats (c2):', ('Slope= '+str(round(slope,3))+'\nP= '+ str(round(p_value,3))).replace(chr(10), ' '))  # was a text label in the panel
print('Panel g (means):', _mean.round(4), 'slope', round(slope,4), 'P', round(p_value,3))

group1 = df_results.loc[df_results.delay_times == 0.01].groupby('subject')['repeat_choice'].mean()
group2 = df_results.loc[df_results.delay_times == 1].groupby('subject')['repeat_choice'].mean()
group3 = df_results.loc[df_results.delay_times == 3].groupby('subject')['repeat_choice'].mean()
group4 = df_results.loc[df_results.delay_times == 10].groupby('subject')['repeat_choice'].mean()

f_statistic, p_value = stats.f_oneway(group1, group2, group3, group4)

c.locator_params(nbins=3)
c2.locator_params(nbins=3)
c2.set_ylim(0.4,0.8)
sns.despine(ax=c2)

# ----------------------------------------------------------------------------------------------------------------

# #############################################################################################
# Panel H
#############################################################################################

df_results = pd.DataFrame()
# df_results['repeat_choice'] = df.loc[df['presented_delays']=='0.01,1.0,3.0,10.0'].groupby(['subject'])['repeat_choice'].mean()
df_results['prob_repeat'] = 0.5* df.loc[(df['delay_times']==0.01)&(df['repeat_choice_side']==1)].groupby(['subject'])['valids'].count()/df.loc[(df['delay_times']==0.01)&(df.vector_answer == 0)].groupby(['subject'])['valids'].count() + 0.5*df.loc[(df['delay_times']==0.01)&(df['repeat_choice_side']==2)].groupby(['subject'])['valids'].count()/df.loc[(df['delay_times']==0.01)&(df.vector_answer == 1)].groupby(['subject'])['valids'].count()
df_results['accuracy'] = df.loc[(df['delay_times']==0.01)].groupby(['subject'])['hit'].mean()
df_results['lapse'] = 1 - df_results['accuracy']

df_results.reset_index(inplace=True)

palette = sns.color_palette(['black'], len(df.subject.unique()))
sns.regplot(x="lapse", y="prob_repeat", data=df_results, color='black',ci=95,ax=d,marker='.', line_kws=dict(linewidth=1.3))
sns.scatterplot(x="lapse", y="prob_repeat", hue='subject',data=df_results, palette=palette,ax=d,legend=False)

d.set_xlabel('Lapse rate')
d.set_ylabel('Repeating bias')
d.hlines(y=0.5,xmin=0.0,xmax=0.3, color='black',linestyle=':')
# plt.legend removed: no labeled artists (hue artists suppressed by legend=False)

slope, intercept, r_value, p_value, std_err = stats.linregress(x = np.array(df_results['prob_repeat']), y = np.array(df_results['lapse']))
print('Fig 1 stats (d):', ('R= '+str(round(r_value**2,3))+'\nP= '+ str(round(p_value,3))).replace(chr(10), ' '))  # was a text label in the panel

df = df.copy()  # defragment before adding column
df['repeat_reward_side'] = df.apply(repeat_reward_side, axis=1)
df_results = pd.DataFrame()
df_results['repeat_choice'] = (0.5* (df.loc[(df['repeat_reward_side']==1)].groupby(groupings)['valids'].count()
                                     /df.loc[(df.reward_side == 0)].groupby(groupings)['valids'].count())
                             + 0.5*(df.loc[(df['repeat_reward_side']==2)].groupby(groupings)['valids'].count()
                                    /df.loc[(df.reward_side == 1)].groupby(groupings)['valids'].count()))
df_results.reset_index(inplace=True)

# sns.lineplot(x='delay_times',y='repeat_choice',data=df_results, legend=False, marker='', color='black', ax=c2)
d.set_xlim(0.0,0.3)
plt.locator_params(nbins=3)
sns.despine(ax=d)
# ----------------------------------------------------------------------------------------------------------------
# #############################################################################################
# Panels L-O: GLM results
# #############################################################################################

file_name = 'panels_l-o_GLMM_stimulus_history_weights_per_animal'
coef_matrix = pd.read_csv(path+file_name+'.csv',  index_col=0)
coef_matrix['const'] = 0
for regressor, panel in zip(['SL','SR','SL:D','SR:D','exp_C','D:exp_C'], [e,e,f,f,g,h]):

    if regressor == 'SR' or regressor == 'SR:D' or regressor == 'SR:D:T' or regressor == 'SR:T':
        main= COLORRIGHT
        light = 'grey'
    elif regressor == 'exp_C' or regressor == 'D:exp_C':
        main = 'indigo'
        light = 'grey'

    if regressor == 'SR':
        plot = pd.DataFrame({'SL': coef_matrix['SL'], 'SR': coef_matrix['SR']})
        sns.violinplot(data=plot, palette=[COLORLEFT, COLORRIGHT], ax=panel,
                       width=0.6, saturation=0.4, linewidth=0,
                       inner=None, zorder=1)
        sns.boxplot(data=plot, ax=panel,
                    width=0.06, showcaps=False, showfliers=False, showmeans=True, meanprops=MEANPROPS,
                    boxprops=BOXPROPS,
                    whiskerprops=dict(zorder=4, linewidth=1, color='#262626'), color='black',
                    medianprops=dict(linewidth=0))
        xA    = np.random.normal(1, 0.15, len(coef_matrix))
        const = 1
        panel.set_xlabel('Left          Right')
        panel.set_title('Stimulus $S_t$', fontsize=7)

    elif regressor == 'SR:D':
        plot = pd.DataFrame({'SL:D': coef_matrix['SL:D'], 'SR:D': coef_matrix['SR:D']})
        # Layer 1: violin shape (shaded, no outline, below dots)
        sns.violinplot(data=plot, palette=[COLORLEFT, COLORRIGHT], ax=panel,
                       width=0.6, saturation=0.4, linewidth=0,
                       inner=None, zorder=1)
        # Layer 3: boxplot on top of dots
        sns.boxplot(data=plot, ax=panel,
                    width=0.06, showcaps=False, showfliers=False, showmeans=True, meanprops=MEANPROPS,
                    boxprops=BOXPROPS, color='black',
                    whiskerprops=dict(zorder=4, linewidth=1, color='#262626'),
                    medianprops=dict(linewidth=0))
        xA    = np.random.normal(1, 0.15, len(coef_matrix))
        const = 1
        panel.set_xlabel('Left          Right')
        panel.set_title('Stimulus x Delay\n $S_t·D_t$', fontsize=7)

    elif regressor == 'SR:T':
        plot = pd.DataFrame({'SL:T': coef_matrix['SL:T'], 'SR:T': coef_matrix['SR:T']})
        # Layer 1: violin shape (shaded, no outline, below dots)
        sns.violinplot(data=plot, palette=[COLORLEFT, COLORRIGHT], ax=panel,
                       width=0.8, saturation=0.4, linewidth=0,
                       inner=None, zorder=1)
        # Layer 3: boxplot on top of dots
        sns.boxplot(data=plot, ax=panel,
                    width=0.06, showcaps=False, showfliers=False, showmeans=True, meanprops=MEANPROPS,
                    boxprops=BOXPROPS,
                    whiskerprops=dict(zorder=4, linewidth=1, color='#262626'),  color='black',
                    medianprops=dict(linewidth=0))
        xA    = np.random.normal(1, 0.15, len(coef_matrix))
        const = 1
        panel.set_xlabel('Left            Right')
        panel.set_title('Stimulus x Trial $S_t·T_t$', fontsize=7)

    elif regressor == 'SR:D:T':
        plot = pd.DataFrame({'SL:D:T': coef_matrix['SL:D:T'], 'SR:D:T': coef_matrix['SR:D:T']})
        # Layer 1: violin shape (shaded, no outline, below dots)
        sns.violinplot(data=plot, palette=[COLORLEFT, COLORRIGHT], ax=panel,
                       width=0.8, saturation=0.4, linewidth=0,
                       inner=None, zorder=1)
        # Layer 3: boxplot on top of dots
        sns.boxplot(data=plot, ax=panel,
                    width=0.06, showcaps=False, showfliers=False, showmeans=True, meanprops=MEANPROPS,
                    boxprops=BOXPROPS,
                    whiskerprops=dict(zorder=4, linewidth=1, color='#262626'), color='black',
                    medianprops=dict(linewidth=0))
        xA    = np.random.normal(1, 0.15, len(coef_matrix))
        const = 1
        panel.set_xlabel('Left            Right')

    elif regressor in ('SL', 'SL:D', 'SL:D:T', 'SL:T'):
        main  = COLORLEFT
        light = 'grey'
        xA    = np.random.normal(0, 0.15, len(coef_matrix))
        const = 0

    else:
        const = 0
        xA    = np.random.normal(0, 0.2, len(coef_matrix))
        # Layer 1: violin shape (shaded, no outline, below dots)
        sns.violinplot(x=coef_matrix['const'].astype(float),
                       y=coef_matrix[regressor].astype(float),
                       data=coef_matrix, width=0.8, color=main, ax=panel,
                       saturation=0.4, linewidth=0,
                       inner=None, zorder=1)
        # Layer 3: boxplot on top of dots
        sns.boxplot(x=coef_matrix['const'].astype(float),
                    y=coef_matrix[regressor].astype(float),
                    data=coef_matrix, ax=panel,
                    width=0.06, showcaps=False, showfliers=False, showmeans=True, meanprops=MEANPROPS,
                    boxprops=BOXPROPS,
                    whiskerprops=dict(zorder=4, linewidth=1, color='#262626'),  color='black',
                    medianprops=dict(linewidth=0))

        if regressor == 'exp_C':
            panel.set_title('Previous Choices $C_{t-k}$', fontsize=7)
        if regressor == 'D:exp_C':
            panel.set_title('Previous Choices\n x Delay $C_{t-k}·D_t$', fontsize=7)
        panel.set_xlabel('')

    panel.hlines(y=0,xmin=-2,xmax=2,linestyle=':', color='black')
    try:
        sns.scatterplot(x=xA,y=regressor,data=coef_matrix,hue=coef_matrix[regressor+'_sig'],palette={0: light, 1: main},ax=panel,alpha=0.9,legend=False, zorder=3)
    except:
        if coef_matrix[regressor+'_sig'].all()==1:
            sns.scatterplot(x=xA,y=regressor,data=coef_matrix,color=main,ax=panel,alpha=0.9,legend=False, zorder=3)
        else:
            sns.scatterplot(x=xA,y=regressor,data=coef_matrix,color='grey',ax=panel,alpha=0.9,legend=False ,zorder=3)

    panel.set_xticks([])
    panel.set(ylabel=None)
    if regressor=='SR' or regressor=='SR:D'  or regressor=='SR:T' or  regressor=='SR:D:T':
        panel.set_xlim(-0.5,1.5)
    else:
        panel.set_xlim(-1.5,1.5)

    if regressor=='D:exp_C':
        panel.set_ylim(-0.05,0.05)
        
    panel.set_ylabel('Weights')
    panel.locator_params(axis='y', nbins=3)
    y_min, y_max = panel.get_ylim()
    if stats.ttest_1samp(coef_matrix[regressor],0)[1] <=0.001:
        panel.text(const-0.13, y_max, '***', fontsize=6)

    elif stats.ttest_1samp(coef_matrix[regressor],0)[1] <=0.01:
        panel.text(const-0.1, y_max, '**')

    elif stats.ttest_1samp(coef_matrix[regressor],0)[1] <=0.05:
        panel.text(const-0.05, y_max, '*')

    else:
        panel.text(const-0.1, y_max, 'ns', fontsize=6)
    sns.despine(ax=panel, top=True, right=True, left=False, bottom=True)

    plt.gca().tick_params(direction='out') #direction

# Panels a and k: schematics
for _slot, _img in [(fig.add_subplot(gs[0, 0:2]), 'Fig 1_task_schematic_render.png'),
                    (fig.add_subplot(gs[2, 4:8]), 'Fig 1_GLM_schematic_render.png')]:
    _slot.imshow(plt.imread(str(ROOT / 'figures' / 'fig_1_behavior' / _img)), interpolation='lanczos')
    _slot.axis('off')

# Left / Right labels under the paired violins (panels l, m)
for _ax in [e, f]:
    _ax.set_xlabel('')
    _ax.spines['bottom'].set_visible(False)  # keep only the Left/Right text
    _ax.set_xticks([0, 1])
    _ax.set_xticklabels(['Left', 'Right'], fontsize=7)
    _ax.tick_params(axis='x', length=0, pad=2)
    for _lab, _col in zip(_ax.get_xticklabels(), [COLORLEFT, COLORRIGHT]):
        _lab.set_color(_col)

# Violins: semi-transparent, no outline
from matplotlib.collections import PolyCollection
for _ax in [e, f, g, h]:
    for _c in _ax.collections:
        if isinstance(_c, PolyCollection):
            _c.set_alpha(0.4)
            _c.set_edgecolor('none')
            _c.set_linewidth(0)

# #############################################################################################
# Panel I: Autocorrelogram for correct
# #############################################################################################

# Original file (33 animals); alternatives: _34_animals, _all_48_animals, _all_51_animals
file_name = 'panel_i_trial_outcome_autocorrelation_by_lag_per_animal'
# file_name = 'panel_i_trial_outcome_autocorrelation_by_lag_per_animal_34_animals'
corr = pd.read_csv(path+file_name+'.csv', index_col=0)
corr = corr[:25]

panel = i

mean = corr.mean(axis=1)
lower, upper = ci95_bootstrap(corr)  # 95% bootstrap CI across animals

x_data = np.arange(1, len(corr)+1)
y_data = mean.values

valid = ~np.isnan(y_data)
x_fit = x_data[valid]
y_fit = y_data[valid]

p0 = [y_fit[0] - y_fit[-1], len(x_fit) / 3]

# Plot raw data + error band first (lower zorder)
panel.plot(x_data, mean, marker='o', color='black', zorder=2)
panel.fill_between(x_data, lower, upper, alpha=0.2, color='black', edgecolor='none', linewidth=0, zorder=1)
panel.hlines(y=0, xmin=0, xmax=25, linestyles=':',color='black', zorder=1)

try:
    popt, pcov = curve_fit(exp_decay, x_fit, y_fit, p0=p0, maxfev=10000)
    a_fit, tau_fit = popt
    perr = np.sqrt(np.diag(pcov))

    x_smooth = np.linspace(x_fit.min(), x_fit.max(), 200)
    y_smooth = exp_decay(x_smooth, *popt)

    # Plot fit last, on top (highest zorder)
    panel.plot(x_smooth, y_smooth, color='crimson', lw=1.3, zorder=3,
               label=f'τ={tau_fit:.2f}±{perr[1]:.2f}')
    panel.legend(fontsize=6, frameon=False, labelcolor='crimson')
except RuntimeError:
    print(f"Exponential fit failed to converge for {file_name}")

panel.set_xlabel('Trial lag')
panel.set_title('Choice outcome', fontsize=8)
sns.despine(ax=panel)

# #############################################################################################
# Panel J: Autocorrelogram for repetition
# #############################################################################################

# Original file (33 animals)
file_name = 'panel_j_repeat_choice_autocorrelation_by_lag_per_animal'
# file_name = 'panel_j_repeat_choice_autocorrelation_by_lag_per_animal_34_animals'
corr = pd.read_csv(path+file_name+'.csv', index_col=0)
corr = corr[:25]

panel = j

mean = corr.mean(axis=1)
lower, upper = ci95_bootstrap(corr)  # 95% bootstrap CI across animals

x_data = np.arange(1, len(corr)+1)
y_data = mean.values

valid = ~np.isnan(y_data)
x_fit = x_data[valid]
y_fit = y_data[valid]

# Skip the first point (lag 1) when fitting
# x_fit = x_fit[1:]
# y_fit = y_fit[1:]

p0 = [y_fit[0] - y_fit[-1], len(x_fit) / 3]

# Plot raw data + error band first (lower zorder) — full data, including lag 1
panel.plot(x_data, mean, marker='o', color='black', zorder=2)
panel.fill_between(x_data, lower, upper, alpha=0.2, color='black', edgecolor='none', linewidth=0, zorder=1)
panel.hlines(y=0, xmin=0, xmax=25, linestyles=':', color='black', zorder=1)

try:
    popt, pcov = curve_fit(exp_decay, x_fit, y_fit, p0=p0, maxfev=10000)
    a_fit, tau_fit = popt
    perr = np.sqrt(np.diag(pcov))

    x_smooth = np.linspace(x_fit.min(), x_fit.max(), 200)
    y_smooth = exp_decay(x_smooth, *popt)

    # Plot fit last, on top (highest zorder)
    panel.plot(x_smooth, y_smooth, color='crimson', lw=1.3, zorder=3,
               label=f'τ={tau_fit:.2f}±{perr[1]:.2f}')
    panel.legend(fontsize=6, frameon=False, labelcolor='crimson')
except RuntimeError:
    print(f"Exponential fit failed to converge for {file_name}")

panel.set_xlabel('Trial indexes')
panel.set_title('Repetitions', fontsize=8)
sns.despine(ax=panel)
plt.subplots_adjust(left=0.07,
                    bottom=0.07,
                    right=0.97,
                    top=0.97,
                    wspace=2.,
                    hspace=0.65)
# plt.tight_layout()
plt.savefig(save_path+'/Fig 1_Behavior_revised.svg', bbox_inches='tight',dpi=300)
from svg_utils import inline_use_elements
inline_use_elements(save_path+'/Fig 1_Behavior_revised.svg')  # markers as real shapes, so panels paste completely

plt.show()
