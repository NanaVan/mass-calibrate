import pandas as pd
from ims_calibrator import IonDatabase, IMSMassCalibrator, BrhoCMassCalibrator

db = IonDatabase("ionic_data.db")
ref_df = pd.read_csv("ref_ions.csv")
all_df = pd.read_csv("all_ions.csv")

# 1. 多项式刻度 (deg=3)
cal_poly = IMSMassCalibrator(db=db)
res_poly = cal_poly.fit(ref_df, deg=3, estimate_sys_err=True)
out_poly = cal_poly.predict(all_df, include_sys_err=True, pull_threshold=2.0)

# 2. (Bρ, C) 刻度
cal_bc = BrhoCMassCalibrator(db=db)
res_bc = cal_bc.fit(ref_df, estimate_sys_err=True)
out_bc = cal_bc.predict(all_df, include_sys_err=True, pull_threshold=2.0)

print(f"Bρ = {res_bc.brho:.8f} ± {res_bc.sig_brho:.2e} T·m")
print(f"C  = {res_bc.C:.6f} ± {res_bc.sig_C:.2e} m  (corr = {res_bc.corr_brho_C:.6f})")
print(
    f"Poly(deg=3): Chi2_raw/dof = {res_poly.chi2_raw:.2f}/{res_poly.dof} "
    f"({res_poly.reduced_chi2_raw:.2f}), sigma_sys = {res_poly.sigma_sys_u:.3e} u/e"
)
print(
    f"(Bρ, C):     Chi2_raw/dof = {res_bc.chi2_raw:.2f}/{res_bc.dof} "
    f"({res_bc.reduced_chi2_raw:.2f}), sigma_sys = {res_bc.sigma_sys_u:.3e} u/e"
)

# 合并对比表（质量差与误差单位均为 keV）
cmp = pd.DataFrame({
    "ion_name": out_poly["ion_name"],
    "diff_poly": out_poly["diff_me_kev"],
    "stat_poly": out_poly["sig_me_stat_kev"],
    "tot_poly": out_poly["sig_me_tot_kev"],
    "diff_bc": out_bc["diff_me_kev"],
    "stat_bc": out_bc["sig_me_stat_kev"],
    "sys_bc": out_bc["sig_me_sys_kev"],
    "tot_bc": out_bc["sig_me_tot_kev"],
    "pull_bc_stat": out_bc["pull_stat"],
    "pull_bc_tot": out_bc["pull"],
    "poly_minus_bc": out_poly["me_fit_kev"] - out_bc["me_fit_kev"],
})

print("\n交叉检验对比 (单位: keV):")
print(cmp.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
