import pandas as pd
from ims_calibrator import IonDatabase, IMSMassCalibrator

# 1. 直接连接 ionic_data.db（无需再传 schema）
db = IonDatabase("ionic_data.db")

# 2. 读入参考离子表（包含 ion_name, freq, sig_freq）
ref_df = pd.read_csv("ref_ions.csv")

# 3. 执行拟合（6 个参考核，deg=2 时 dof=3，deg=3 时 dof=2）
cal = IMSMassCalibrator(db=db)
res = cal.fit(ref_df, deg=3, estimate_sys_err=True)

print(f"Chebyshev 系数: {res.coeffs}")
print(f"系数误差:       {res.perr}")
print(f"Chi2 / dof:     {res.chi2:.3f} / {res.dof} (Reduced Chi2 = {res.reduced_chi2:.3f})")
print(f"sigma_sys:      {res.sigma_sys_u:.3e} u/e")

# 4. 绘制偏差图（带留一法验证）
fig = cal.plot_residuals(show_loocv=True)
fig.savefig("calibration_residuals.png", dpi=150)

# 5. 输入所有待测离子，输出最终质量结果 CSV
all_ions_df = pd.read_csv("all_ions.csv")
out_df = cal.predict(
    all_ions_df,
    output_csv="final_masses.csv",
    include_sys_err=True,
    pull_threshold=1.0
)

cols = [
    "ion_name", "source", "me_fit_kev", "sig_me_fit_kev",
    "me_lit_kev", "diff_me_kev", "pull", "consist_lit_value"
]
print("\n最终质量刻度结果:")
print(out_df[cols].to_string(index=False))
