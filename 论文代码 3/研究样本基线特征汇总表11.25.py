import pandas as pd
import numpy as np

# =========================
# 1. 读入数据 & 选 2018 基线
# =========================
file_path = "output_standardized(3)(1).xlsx"
df = pd.read_excel(file_path)

# 只保留 2018 这一轮（wave == 4）
df_base = df[df["wave"] == 4].copy()

# 只保留 AST / PST 非缺失的样本
df_base = df_base[df_base["AST"].notna() & df_base["PST"].notna()]

# =======================================
# 2. 按 AST / PST 构造四个屏幕使用交叉组
#    High Active: AST >= 4
#    Low  Active: AST <  4
#    High Passive: PST >= 2
#    Low  Passive: PST <  2
# =======================================
df_base["AST_group"] = np.where(df_base["AST"] >= 4, "High", "Low")
df_base["PST_group"] = np.where(df_base["PST"] >= 2, "High", "Low")

df_base["Group"] = (
    df_base["AST_group"].map({"High": "High Active", "Low": "Low Active"})
    + " + "
    + df_base["PST_group"].map({"High": "High Passive", "Low": "Low Passive"})
)

# 与表格顺序一致的列顺序
group_order = [
    "High Active + High Passive",
    "High Active + Low Passive",
    "Low Active + High Passive",
    "Low Active + Low Passive",
]

# =========================
# 3. 构造年龄分组、婚姻二分类、居住地
# =========================

# 年龄：45–54, 55–64, ≥65
df_base["age_group"] = pd.cut(
    df_base["age"],
    bins=[45, 54, 64, 120],
    labels=[1, 2, 3],
    include_lowest=True,
    right=True,
).astype(int)

# 婚姻状态二分类：Partnered vs Unpartnered
# 这里假定 marry==1/2 视为有伴侣，其余为无伴侣
def marital_to_binary(x):
    if pd.isna(x):
        return np.nan
    return 1 if x in [1, 2] else 0

df_base["marital_binary"] = df_base["marry"].apply(marital_to_binary)

# 户口：直接用 rural2(户口2分类)
df_base["residence"] = df_base["rural2 (户口2分类)"]

# =========================
# 4. 一些格式化的小工具函数
# =========================

def mean_sd(series: pd.Series) -> str:
    """返回 '均值 ± 标准差' 的字符串"""
    s = series.dropna()
    return f"{s.mean():.2f} ± {s.std():.2f}"

def n_pct(series: pd.Series, value) -> str:
    """返回 'n (xx.x%)' 的字符串"""
    s = series.dropna()
    n = (s == value).sum()
    denom = len(s)
    pct = n / denom * 100 if denom > 0 else np.nan
    return f"{n} ({pct:.1f}%)"

rows = []

def add_header(text: str):
    """添加分节标题行（只在第一列显示标题）"""
    row = {"Variable": text}
    for g in group_order:
        row[g] = ""
    row["Total"] = ""
    rows.append(row)

def add_sample_size():
    """添加样本量行"""
    row = {"Variable": "Sample size (n)"}
    for g in group_order:
        row[g] = (df_base["Group"] == g).sum()
    row["Total"] = len(df_base)
    rows.append(row)

def add_cat_row(label: str, col: str, value):
    """添加分类变量的一行（n, %）"""
    row = {"Variable": label}
    for g in group_order:
        s = df_base.loc[df_base["Group"] == g, col]
        row[g] = n_pct(s, value)
    row["Total"] = n_pct(df_base[col], value)
    rows.append(row)

def add_cont_row(label: str, col: str):
    """添加连续变量的一行（均值 ± SD）"""
    row = {"Variable": label}
    for g in group_order:
        s = df_base.loc[df_base["Group"] == g, col]
        row[g] = mean_sd(s)
    row["Total"] = mean_sd(df_base[col])
    rows.append(row)

# =========================
# 5. 按你图里的顺序逐行生成表格
# =========================

# ---- Demographics & Socioeconomics ----
add_header("Demographics & Socioeconomics")
add_sample_size()
add_cat_row("Age = 45–54 years (n, %)", "age_group", 1)
add_cat_row("Age = 55–64 years (n, %)", "age_group", 2)
add_cat_row("Age ≥ 65 years (n, %)", "age_group", 3)

add_cat_row("Sex = 1 (n, %)", "ragender", 1)
add_cat_row("Sex = 0 (n, %)", "ragender", 0)

add_cat_row("Education = 1 (n, %)", "raeducl", 1)
add_cat_row("Education = 2 (n, %)", "raeducl", 2)
add_cat_row("Education = 3 (n, %)", "raeducl", 3)

add_cat_row("Marital status (binary) = Partnered (n, %)", "marital_binary", 1)
add_cat_row("Marital status (binary) = Unpartnered (n, %)", "marital_binary", 0)

add_cat_row("Residence (rural/urban) = 0 (n, %)", "residence", 0)
add_cat_row("Residence (rural/urban) = 1 (n, %)", "residence", 1)

add_cat_row(
    "Weekly moderate/vigorous PA = 1.0 (n, %)",
    "phy_actb (是否每周中等或者剧烈身体活动)",
    1,
)

# ---- Health & Function ----
add_header("Health & Function")
add_cont_row("Cognitive score (29-item), mean ± SD", "new29")
add_cont_row("Depression (CESD-10, higher=worse), mean ± SD", "cesd")
add_cont_row("Number of chronic conditions, mean ± SD", "chronicnum")

# ---- Lifestyle & Social Participation ----
add_header("Lifestyle & Social Participation")
add_cont_row("Social participation score, mean ± SD", "social")
add_cont_row("Smoking score, mean ± SD", "smoke_score")
add_cont_row("Drinking score, mean ± SD", "drink_score")
add_cont_row("Sleep score, mean ± SD", "sleep_score")

# ---- Digital exposures (baseline, 2018) ----
add_header("Digital exposures (baseline, 2018)")
add_cont_row("Active digital use (AST), mean ± SD", "AST")
add_cont_row("Passive digital use (PST), mean ± SD", "PST")

# =========================
# 6. 生成最终 DataFrame 并导出
# =========================
baseline_table = pd.DataFrame(rows)

# 列顺序：变量名 + 4 组 + 总体
baseline_table = baseline_table[
    ["Variable"] + group_order + ["Total"]
]

# 导出为 Excel（可直接拿去排版）
baseline_table.to_excel("baseline_table_by_AST_PST.xlsx", index=False)

print("完成！表格已保存为 baseline_table_by_AST_PST.xlsx")
print(baseline_table.head(10))
