# -*- coding: utf-8 -*-
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import t

# ================================
# 0. 画图/风格设置
# ================================
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.linewidth'] = 1.2
plt.rcParams['xtick.direction'] = 'out'
plt.rcParams['ytick.direction'] = 'out'
plt.rcParams['axes.unicode_minus'] = False

sns.set(style="ticks", font_scale=1.1, rc={  # 稍微缩小字号以适应紧凑布局
    "axes.edgecolor": "black",
    "axes.linewidth": 1.2,
    "grid.linestyle": "",
})

# ================================
# 1. 读取与基本处理（保持原逻辑不变）
# ================================
infile = r"output_standardized(3)(1).xlsx"
df = pd.read_excel(infile)

df['wave'] = df['wave'].astype(str)
df['_wave_int'] = df['wave'].astype(int)


def classify_ast(x):
    if 0 <= x <= 3:
        return 'Low Active'
    elif 4 <= x <= 6:
        return 'High Active'
    return None


def classify_pst(x):
    if x <= 1:
        return 'Low Passive'
    elif x == 2:
        return 'High Passive'
    return None


mask_45 = df['_wave_int'].isin([4, 5])
df.loc[mask_45, 'AST_group'] = df.loc[mask_45, 'AST'].apply(classify_ast)
df.loc[mask_45, 'PST_group'] = df.loc[mask_45, 'PST'].apply(classify_pst)

id_group_ref = (
    df[mask_45]
    .groupby('ID')[['AST_group', 'PST_group']]
    .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else None)
    .reset_index()
)
df = df.merge(id_group_ref, on='ID', how='left', suffixes=('', '_filled'))
for col in ['AST_group', 'PST_group']:
    df[col] = df[col].combine_first(df[col + '_filled'])

df['group_label'] = df['AST_group'].astype(str) + " + " + df['PST_group'].astype(str)


def age_group(age):
    if 45 <= age < 55:
        return "45–54"
    elif 55 <= age < 65:
        return "55–64"
    elif age >= 65:
        return "65+"
    return None


df['age_group'] = df['age'].apply(age_group)
df_clean = df.dropna(subset=['group_label', 'new29'])
wave_to_year = {'3': 2015, '4': 2018, '5': 2020}
df_clean['year'] = df_clean['wave'].map(wave_to_year).astype(int)
baseline_value = 17.3040990213011


# ================================
# 2. 统计处理（均值 & 变化率）
# ================================
def ci_mean(vals):
    vals = pd.to_numeric(vals, errors="coerce").dropna().values
    n = len(vals)
    if n <= 1: return np.nan, np.nan, np.nan, n
    mean = float(np.mean(vals))
    sd = float(np.std(vals, ddof=1))
    se = sd / np.sqrt(n)
    tcrit = t.ppf(0.975, df=n - 1)
    return mean, mean - tcrit * se, mean + tcrit * se, n


# 核心统计逻辑
stats_list = []
# 计算各年龄段
for (ag, grp, w), gg in df_clean.groupby(['age_group', 'group_label', '_wave_int']):
    mean, lo, hi, n = ci_mean(gg['new29'])
    stats_list.append({"age_group": ag, "group_label": grp, "wave": w, "mean": mean, "ci_lo": lo, "ci_hi": hi,
                       "year": wave_to_year[str(w)]})
# 计算 Overall
for (grp, w), gg in df_clean.groupby(['group_label', '_wave_int']):
    mean, lo, hi, n = ci_mean(gg['new29'])
    stats_list.append({"age_group": "Overall", "group_label": grp, "wave": w, "mean": mean, "ci_lo": lo, "ci_hi": hi,
                       "year": wave_to_year[str(w)]})

stats_df = pd.DataFrame(stats_list)


# 计算相对变化率
def add_rel(df_in):
    base = df_in[df_in['wave'] == 3][['age_group', 'group_label', 'mean']].rename(columns={'mean': 'baseline'})
    df_out = df_in.merge(base, on=['age_group', 'group_label'])
    df_out['rel'] = (df_out['mean'] - df_out['baseline']) / df_out['baseline']
    df_out['rel_lo'] = (df_out['ci_lo'] - df_out['baseline']) / df_out['baseline']
    df_out['rel_hi'] = (df_out['ci_hi'] - df_out['baseline']) / df_out['baseline']
    df_out.loc[df_out['wave'] == 3, ['rel', 'rel_lo', 'rel_hi']] = 0
    return df_out


stats_df = add_rel(stats_df)

# ================================
# 3. 画图：左右分布 (2x4 布局) - 大字体优化版
# ================================

# 1. 增加 figsize 宽度和高度，给大字号留出空间
fig, axes = plt.subplots(2, 4, figsize=(24, 13))

# 定义字号常量，方便统一修改
FONT_SIZE_MAIN_TITLE = 22  # 右侧大标题
FONT_SIZE_SUB_TITLE = 18  # 子图标题
FONT_SIZE_LABEL = 16  # 坐标轴轴名 (Year, Score等)
FONT_SIZE_TICK = 14  # 坐标轴刻度 (2015, 14.5等)
FONT_SIZE_LEGEND = 15  # 图例文字
FONT_SIZE_ANNOT = 13  # 图内小字 (2015 baseline)

# 定义年龄组顺序和位置
age_cats = ["Overall", "45–54", "55–64", "65+"]
left_pos = [(0, 0), (0, 1), (1, 0), (1, 1)]
right_pos = [(0, 2), (0, 3), (1, 2), (1, 3)]

# 颜色设置
palette = sns.color_palette("Set1", n_colors=4)
color_map = dict(zip(stats_df['group_label'].unique(), palette))

# --- 绘制左侧：绝对分数图 ---
for i, age_cat in enumerate(age_cats):
    ax = axes[left_pos[i]]
    data_sub = stats_df[stats_df['age_group'] == age_cat]

    sns.lineplot(data=data_sub, x='year', y='mean', hue='group_label',
                 marker='o', palette=color_map, ax=ax, linewidth=2.5, markersize=9)

    ax.axhline(y=baseline_value, color='gray', linestyle='--', linewidth=1, alpha=0.7)

    # 设置子图标题
    ax.set_title(f"Age: {age_cat}" if age_cat != "Overall" else "Overall",
                 fontsize=FONT_SIZE_SUB_TITLE, weight='bold', pad=20)

    # 设置坐标轴刻度和标签
    ax.set_xticks([2015, 2018, 2020])
    ax.tick_params(axis='both', labelsize=FONT_SIZE_TICK)
    ax.set_ylim(14.5, 18.5)

    ax.set_xlabel("Year", fontsize=FONT_SIZE_LABEL)
    if i % 2 == 0:
        ax.set_ylabel("Standardized Cognitive Z-score", fontsize=FONT_SIZE_LABEL)
    else:
        ax.set_ylabel("")

    ax.legend().remove()
    sns.despine(ax=ax)

    # 标注 2015 baseline
    ax.text(2015.1, baseline_value + 0.12, '2015 baseline',
            color='gray', fontsize=FONT_SIZE_ANNOT)

# --- 绘制右侧：相对变化率图 ---
for i, age_cat in enumerate(age_cats):
    ax = axes[right_pos[i]]
    sub = stats_df[stats_df['age_group'] == age_cat].sort_values('year')

    for grp, gg in sub.groupby('group_label'):
        yerr = [gg['rel'] - gg['rel_lo'], gg['rel_hi'] - gg['rel']]
        ax.errorbar(gg['year'], gg['rel'], yerr=yerr, fmt='o-',
                    capsize=5, label=grp, color=color_map[grp], linewidth=2, markersize=8)

    ax.axhline(0, color='gray', linestyle='--', linewidth=1, alpha=0.7)
    ax.set_title(f"Age group: {age_cat}", fontsize=FONT_SIZE_SUB_TITLE, pad=20)

    ax.set_xticks([2015, 2018, 2020])
    ax.tick_params(axis='both', labelsize=FONT_SIZE_TICK)

    ax.set_xlabel("Year", fontsize=FONT_SIZE_LABEL)
    if i % 2 == 0:
        ax.set_ylabel("Relative Change vs Baseline", fontsize=FONT_SIZE_LABEL)
    else:
        ax.set_ylabel("")

    sns.despine(ax=ax)

# --- 整体布局调整 ---

# 1. 调整子图间距，防止大字体重叠
# w_pad 增加左右间距，h_pad 增加上下间距
plt.tight_layout(rect=[0.02, 0.02, 0.98, 0.88], w_pad=4.5, h_pad=6.0)

# 2. 放置总图例 (位于左半部分上方)
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(0.28, 0.96),
           ncol=2, frameon=False,
           title="Active + Passive Group",
           title_fontsize=FONT_SIZE_LEGEND + 2,
           fontsize=FONT_SIZE_LEGEND)

# 3. 放置右侧板块的大标题
fig.text(0.74, 0.93, "Baseline-relative change (with 95% CI)",
         fontsize=FONT_SIZE_MAIN_TITLE, ha='center', weight='bold')

# 保存图片
plt.savefig("standardized_large_font_layout.png", dpi=600, bbox_inches='tight')
plt.show()