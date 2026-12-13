"""Add the surrogate refit and the feature-sensitivity results to the summary tables."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from config import C, DERIVED, DERIVED_DIR, RAW, FIGURES, SUPP_DATA, SOURCE_DATA, TWIN_TABLE
import json, re, time, warnings
import numpy as np, pandas as pd

# ----------------------------------------------------------------------
# Add the original-model replication and the feature-sensitivity results to the report
import os, numpy as np, pandas as pd
cache = DERIVED_DIR
BA = pd.read_csv(os.path.join(cache, "rainbow_botorch_anchor.csv")); BS = pd.read_csv(os.path.join(cache, "rainbow_botorch_sobol.csv")); BR = pd.read_csv(os.path.join(cache, "rainbow_botorch_sobol_fwhm_rowsets.csv")); SX = pd.read_csv(os.path.join(cache, "rainbow_feature_sensitivity.csv"))
def md(df, nd=2):
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f": d[c] = d[c].map(lambda v: "" if pd.isna(v) else f"{v:.{nd}f}")
    cols = [str(c).replace("|", "\\|") for c in d.columns]
    return "\n".join(["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"] + ["| " + " | ".join(str(v).replace("|", "\\|") for v in r.values) + " |" for _, r in d.iterrows()])
assert BA.rep.nunique() == 10 and len(BA) == 20
a = BA.groupby("kernel")[["R2_Ep", "R2_PLQY", "R2_FWHM", "trainR2_Ep", "trainR2_PLQY", "trainR2_FWHM", "cover90_Ep", "cover90_PLQY", "cover90_FWHM"]].agg(["mean", "min", "max"])
rowsA = []
for k in a.index:
    for p_, nm in [("Ep", "峰能量"), ("PLQY", "PLQY"), ("FWHM", "半高宽")]:
        rowsA.append({"核函数": "RBF" if k == "RBF" else "Matern(库默认)", "性质": nm, "留出R2均值": a.loc[k, ("R2_" + p_, "mean")], "最小": a.loc[k, ("R2_" + p_, "min")], "最大": a.loc[k, ("R2_" + p_, "max")],
                      "训练集R2均值": a.loc[k, ("trainR2_" + p_, "mean")], "90%区间覆盖率均值": a.loc[k, ("cover90_" + p_, "mean")], "原文报告": {"Ep": 0.99, "PLQY": 0.93, "FWHM": 0.62}[p_]})
TA = pd.DataFrame(rowsA)
bs = BS[BS.kernel == "RBF"].copy(); bs["output"] = bs.output.map({"Ep": "峰能量", "PLQY": "PLQY", "FWHM": "半高宽"})
bs = bs.rename(columns={"output": "输出", "input": "输入", "first": "复算一阶", "total": "复算总阶", "paper_first": "原文一阶", "paper_total": "原文总阶"})[["输出", "输入", "复算一阶", "复算总阶", "原文一阶", "原文总阶"]]
br = BR[["rows", "kernel", "n", "insample_R2", "DDAB_first", "DDAB_total", "Cs_first", "Cs_total", "Pb_first", "Pb_total"]].rename(columns={"rows": "行集合", "kernel": "核函数", "insample_R2": "训练集R2", "DDAB_first": "DDAB一阶", "DDAB_total": "DDAB总阶", "Cs_first": "Cs一阶", "Cs_total": "Cs总阶", "Pb_first": "Pb一阶", "Pb_total": "Pb总阶"})
sx = SX.set_index("config")[["n_I", "n_Cl", "FWHM_median", "slope_diff", "perm_p", "PLQY_opt_ratio_I", "opt_lo", "opt_hi", "prho_ratio_FWHM_I", "prho_ratio_FWHM_Cl", "rho_DDAB_FWHM_I", "DDAB_share_FWHM_I", "cvR2_FWHM_I", "DDAB_share_FWHM_Cl", "cvR2_FWHM_Cl"]].T.reset_index().rename(columns={"index": "统计量"})
add = f"""
## 6. 用作者的原模型复核（BoTorch 0.7.2 / GPyTorch 1.9.0 / PyTorch 1.12.1，MixedSingleTaskGP）

作者训练表，335 行（发光且半高宽低于上限），10 次随机 80/20 切分（与第 2 节相同的切分）。

{md(TA)}

## 7. 用原模型类型复算 Sobol 指数（RBF 核，335 行，均匀采样 5 个连续输入和 6 种配体）

{md(bs)}

半高宽在不同行集合下的结果（检验把封顶行或不发光行留在训练表里是否会得到原文的 DDAB 主导）：

{md(br)}

原文：DDAB 一阶 0.66、总阶 0.77。作者表中按 DDAB 用量四等分，最低一档有 21% 的行半高宽封顶、31% 不发光，其余三档封顶比例不超过 1%。

## 8. 特征提取设置的敏感性

每列是一种设置（只改一项）。slope_diff 为配体链长斜率之差（碘减氯），PLQY_opt_ratio_I 为碘体系 PLQY 最优 Pb:Cs，prho 为控制峰能量后的秩相关，DDAB_share 为折外置换重要性中 DDAB 的占比。

{md(sx, 3)}
"""
rep = open("REPORT.md", encoding="utf-8").read()
old = "- 高斯过程用的是 scikit-learn 实现，不是作者的 BoTorch 混合变量模型；第 2、4 节与原文的差异可能来自模型差别，需用原模型复核后才能下结论。"
assert old in rep
rep = rep.replace(old, "- 第 2、4 节用的是 scikit-learn 高斯过程和随机森林；第 6、7 节改用作者的原模型类型。作者数字孪生的训练脚本没有公开，核函数先验、拟合设置和所用切分可能与此处不同。\n- 第 6 节只有 10 次切分，不能排除原文那一次切分恰好特别有利。")
i = rep.index("## 5. 限制"); rep = rep[:i] + add.lstrip("\n") + "\n" + rep[i:].replace("## 5. 限制", "## 9. 限制")
open("REPORT.md", "w", encoding="utf-8").write(rep)
BA.to_csv("rainbow_botorch_random_splits.csv", index=False); BS.to_csv("rainbow_botorch_sobol.csv", index=False)
print(md(TA)); print(len(rep), "chars")
