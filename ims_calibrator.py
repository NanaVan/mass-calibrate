#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import re
import sqlite3
from dataclasses import dataclass
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.polynomial import Chebyshev, chebyshev as cheb
from scipy.optimize import brentq, least_squares

# CODATA 2022 常量（与 gen_nubase.py 完全一致）
ME_U = 5.485799090441e-4             # 电子质量 (u)
KEV_TO_U = 1.07354410083e-6          # 1 keV 对应的 u
U_TO_KEV = 1.0 / KEV_TO_U            # 1 u 对应的 keV
M_E_KEV = ME_U * U_TO_KEV            # 电子质量 (keV)

# 国际单位制常量（用于 Bρ [T·m] 与 C [m] 计算）
C_LIGHT = 299792458.0                # 光速 (m/s, 精确值)
U_TO_KG = 1.66053906892e-27          # 原子质量单位 (kg)
E_CHARGE = 1.602176634e-19           # 元电荷 (C, 精确值)
U_OVER_E_SI = U_TO_KG / E_CHARGE     # 1 u/e 对应的 kg/C (T·m·s/m)


def _format_val_err(val: float, err: float) -> str:
    """将数值与误差格式化为紧凑括号形式，如 8.1303(6), 277.290(9)"""
    if not np.isfinite(err) or err <= 0:
        return f"{val:.6g}"
    exp = int(np.floor(np.log10(abs(err))))
    err_digit = int(round(err / (10.0 ** exp)))
    if err_digit == 10:
        err_digit = 1
        exp += 1
    if exp < 0:
        decimals = -exp
        return f"{val:.{decimals}f}({err_digit})"
    rounded_val = round(val, -exp)
    rounded_err = err_digit * (10 ** exp)
    return f"{rounded_val:.0f}({rounded_err:.0f})"


def _format_sys_kev_range(q_arr: np.ndarray, sigma_sys_u: float) -> str:
    """将 sigma_sys (u/e) 按电荷态数组格式化为 keV 说明文本"""
    if sigma_sys_u <= 0.0 or len(q_arr) == 0:
        return "0 keV"
    vals = q_arr * sigma_sys_u * U_TO_KEV
    vmin, vmax = float(np.min(vals)), float(np.max(vals))
    if vmax - vmin < 0.1:
        return f"~{0.5 * (vmin + vmax):.1f} keV"
    return f"{vmin:.1f}–{vmax:.1f} keV"


class IonDatabase:
    """对接 ionic_data.db (表名: IONICDATA)，支持 '208Pb81(0)+' 格式及新核素回退查询"""

    _ION_PATTERN = re.compile(r"^\s*(\d+)([A-Za-z]{1,2})(\d+)\(([0-9A-Za-z])\)\+?\s*$")

    def __init__(self, db_path: str = "ionic_data.db"):
        self.db_path = db_path

    @classmethod
    def parse_ion_name(cls, ion_name: str) -> Tuple[int, str, int, str]:
        """解析 '208Pb81(0)+'，返回 (A, ELEMENT, Q, ISOMERIC)"""
        m = cls._ION_PATTERN.match(ion_name)
        if not m:
            raise ValueError(
                f"无法解析离子名称 '{ion_name}'，请使用标准格式如 '208Pb81(0)+'。"
            )
        A = int(m.group(1))
        element = m.group(2).capitalize()
        Q = int(m.group(3))
        isomeric = m.group(4)
        return A, element, Q, isomeric

    @staticmethod
    def format_ion_name(A: int, element: str, Q: int, isomeric: str) -> str:
        """统一格式化输出离子名称"""
        return f"{A}{element}{Q}({isomeric})+"

    def query_ions(self, ion_names: List[str], allow_new: bool = False) -> pd.DataFrame:
        """
        批量查询离子信息。
        - allow_new=False (用于参考离子 fit): 查不到则报错。
        - allow_new=True  (用于目标离子 predict): 查不到则标记 source='new'，
          并按 (ELEMENT, Q) 回退查询 Z 与电子结合能。
        """
        sql_exact = """
            SELECT A, ELEMENT, Q, Z, N, ISOMERIC, TYPE,
                   MASS, MASSACC, BINDING_ENERGY, SOURCE
            FROM IONICDATA
            WHERE A = ? AND ELEMENT = ? AND Q = ? AND ISOMERIC = ?
            LIMIT 1
        """
        sql_be_fallback = """
            SELECT Z, TYPE, BINDING_ENERGY
            FROM IONICDATA
            WHERE ELEMENT = ? AND Q = ?
            LIMIT 1
        """

        records = []
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.cursor()
            for raw_name in ion_names:
                A, elem, Q, iso = self.parse_ion_name(raw_name)
                std_name = self.format_ion_name(A, elem, Q, iso)

                cur.execute(sql_exact, (A, elem, Q, iso))
                row = cur.fetchone()

                if row is not None:
                    (
                        a_val, elem_val, q_val, z_val, n_val, iso_val, type_val,
                        mass_u, mass_acc_u, be_ev, source
                    ) = row

                    be_kev = float(be_ev) / 1e3
                    mq_lit = float(mass_u) / q_val
                    sig_mq_lit = float(mass_acc_u) / q_val

                    m_atom_u = float(mass_u) + q_val * ME_U - be_kev * KEV_TO_U
                    me_lit_kev = (m_atom_u - a_val) * U_TO_KEV
                    sig_me_lit_kev = float(mass_acc_u) * U_TO_KEV

                    records.append({
                        "ion_name": raw_name,
                        "std_ion_name": std_name,
                        "A": a_val,
                        "ELEMENT": elem_val,
                        "Z": z_val,
                        "N": n_val,
                        "q": q_val,
                        "ISOMERIC": iso_val,
                        "charge_type": type_val,
                        "source": source,
                        "m_over_q_lit": mq_lit,
                        "sig_m_over_q_lit": sig_mq_lit,
                        "me_lit_kev": me_lit_kev,
                        "sig_me_lit_kev": sig_me_lit_kev,
                        "be_removed_kev": be_kev,
                    })
                else:
                    if not allow_new:
                        raise KeyError(
                            f"参考离子 '{raw_name}' 在 IONICDATA 中未找到 "
                            f"(A={A}, ELEMENT='{elem}', Q={Q}, ISOMERIC='{iso}')"
                        )
                    cur.execute(sql_be_fallback, (elem, Q))
                    fb_row = cur.fetchone()
                    if fb_row is not None:
                        z_val, type_val, be_ev = fb_row
                        be_kev = float(be_ev) / 1e3
                        n_val = A - int(z_val)
                    else:
                        z_val, n_val, type_val, be_kev = np.nan, np.nan, "unknown", np.nan

                    records.append({
                        "ion_name": raw_name,
                        "std_ion_name": std_name,
                        "A": A,
                        "ELEMENT": elem,
                        "Z": z_val,
                        "N": n_val,
                        "q": Q,
                        "ISOMERIC": iso,
                        "charge_type": type_val,
                        "source": "new",
                        "m_over_q_lit": np.nan,
                        "sig_m_over_q_lit": np.nan,
                        "me_lit_kev": np.nan,
                        "sig_me_lit_kev": np.nan,
                        "be_removed_kev": be_kev,
                    })

        return pd.DataFrame(records)


# =====================================================================
# 方法一：切比雪夫多项式刻度 (IMSMassCalibrator)
# =====================================================================

@dataclass
class ChebFitResult:
    deg: int
    domain: Tuple[float, float]
    coeffs: np.ndarray
    perr: np.ndarray
    cov: np.ndarray
    chi2_raw: float             # 未加系统误差前的原始 chi2
    reduced_chi2_raw: float     # 未加系统误差前的原始 reduced chi2
    chi2: float                 # 加入系统误差后的 chi2
    dof: int
    reduced_chi2: float
    sigma_sys_u: float
    ref_df: pd.DataFrame


class IMSMassCalibrator:
    """
    基于切比雪夫多项式的储存环等时性质量刻度器。
    采用迭代有效方差加权最小二乘，保留完整协方差矩阵并将输出误差拆分为：
    统计+传递误差 (stat)、系统误差 (sys)、总误差 (tot)。
    """

    def __init__(self, db: Optional[IonDatabase] = None):
        self.db = db
        self.result: Optional[ChebFitResult] = None

    @staticmethod
    def _eval_derivative(coeffs: np.ndarray, domain: Tuple[float, float], f: np.ndarray) -> np.ndarray:
        cheb_obj = Chebyshev(coeffs, domain=domain)
        return cheb_obj.deriv(1)(f)

    def _fit_once(
        self,
        f: np.ndarray,
        sig_f: np.ndarray,
        mq_lit: np.ndarray,
        sig_mq_lit: np.ndarray,
        deg: int,
        domain: Tuple[float, float],
        sigma_sys_u: float = 0.0,
        max_iter: int = 10,
    ):
        xmin, xmax = domain
        x_scaled = (2.0 * f - (xmax + xmin)) / (xmax - xmin)
        T = cheb.chebvander(x_scaled, deg)

        sig_eff = np.sqrt(sig_mq_lit ** 2 + sigma_sys_u ** 2)
        coeffs = None
        cov = None

        for _ in range(max_iter):
            W = 1.0 / sig_eff
            T_w = T * W[:, None]
            y_w = mq_lit * W
            coeffs_new, _, _, _ = np.linalg.lstsq(T_w, y_w, rcond=None)

            dmq_df = self._eval_derivative(coeffs_new, domain, f)
            sig_eff_new = np.sqrt(sig_mq_lit ** 2 + (dmq_df * sig_f) ** 2 + sigma_sys_u ** 2)

            if coeffs is not None and np.allclose(coeffs_new, coeffs, rtol=1e-12, atol=1e-15):
                coeffs = coeffs_new
                sig_eff = sig_eff_new
                W = 1.0 / sig_eff
                T_w = T * W[:, None]
                cov = np.linalg.inv(T_w.T @ T_w)
                break

            coeffs = coeffs_new
            sig_eff = sig_eff_new
        else:
            W = 1.0 / sig_eff
            T_w = T * W[:, None]
            cov = np.linalg.inv(T_w.T @ T_w)

        mq_fit = Chebyshev(coeffs, domain=domain)(f)
        dmq_df = self._eval_derivative(coeffs, domain, f)
        sig_stat = np.sqrt(sig_mq_lit ** 2 + (dmq_df * sig_f) ** 2)
        chi2 = float(np.sum(((mq_fit - mq_lit) / sig_eff) ** 2))
        return coeffs, cov, chi2, sig_stat, sig_eff, mq_fit

    def fit(
        self,
        ref_input: pd.DataFrame,
        deg: int = 3,
        estimate_sys_err: bool = True,
    ) -> ChebFitResult:
        df = ref_input.copy().reset_index(drop=True)
        if self.db is not None and "m_over_q_lit" not in df.columns:
            db_info = self.db.query_ions(df["ion_name"].astype(str).tolist(), allow_new=False)
            db_info = db_info.drop(columns=["ion_name"]).reset_index(drop=True)
            df = pd.concat([df, db_info], axis=1)

        n = len(df)
        dof = n - (deg + 1)
        if dof <= 0:
            raise ValueError(f"切比雪夫拟合 (deg={deg}) 至少需要 {deg + 2} 个参考离子（当前仅 {n} 个）。")

        f = df["freq"].to_numpy(dtype=float)
        sig_f = df["sig_freq"].to_numpy(dtype=float)
        mq_lit = df["m_over_q_lit"].to_numpy(dtype=float)
        sig_mq_lit = df["sig_m_over_q_lit"].to_numpy(dtype=float)
        domain = (float(np.min(f)), float(np.max(f)))

        coeffs, cov, chi2_raw, sig_stat, sig_eff, mq_fit = self._fit_once(
            f, sig_f, mq_lit, sig_mq_lit, deg, domain, sigma_sys_u=0.0
        )
        chi2 = chi2_raw
        sigma_sys_u = 0.0

        if estimate_sys_err and (chi2_raw / dof) > 1.0:
            def obj(s_sys):
                _, _, c2, _, _, _ = self._fit_once(
                    f, sig_f, mq_lit, sig_mq_lit, deg, domain, sigma_sys_u=s_sys
                )
                return c2 / dof - 1.0

            upper = max(float(np.std(mq_fit - mq_lit)) * 5.0, 1e-4)
            while obj(upper) > 0:
                upper *= 2.0
            sigma_sys_u = float(brentq(obj, 0.0, upper, xtol=1e-12))
            coeffs, cov, chi2, sig_stat, sig_eff, mq_fit = self._fit_once(
                f, sig_f, mq_lit, sig_mq_lit, deg, domain, sigma_sys_u=sigma_sys_u
            )

        perr = np.sqrt(np.maximum(np.diag(cov), 0.0))
        q = df["q"].to_numpy(dtype=float)
        df["m_over_q_fit"] = mq_fit
        df["res_kev"] = (mq_fit - mq_lit) * q * U_TO_KEV
        df["sig_stat_kev"] = sig_stat * q * U_TO_KEV      # 仅文献+频率统计误差（用于绘图误差棒）
        df["sig_sys_kev"] = sigma_sys_u * q * U_TO_KEV    # 系统误差
        df["sig_eff_kev"] = sig_eff * q * U_TO_KEV        # 总有效误差

        self.result = ChebFitResult(
            deg=deg,
            domain=domain,
            coeffs=coeffs,
            perr=perr,
            cov=cov,
            chi2_raw=chi2_raw,
            reduced_chi2_raw=chi2_raw / dof,
            chi2=chi2,
            dof=dof,
            reduced_chi2=chi2 / dof,
            sigma_sys_u=sigma_sys_u,
            ref_df=df,
        )
        return self.result

    def predict(
        self,
        ions_input: pd.DataFrame,
        output_csv: Optional[str] = None,
        include_sys_err: bool = True,
        pull_threshold: float = 2.0,
    ) -> pd.DataFrame:
        if self.result is None:
            raise RuntimeError("请先调用 fit() 完成拟合。")

        df = ions_input.copy().reset_index(drop=True)
        if self.db is not None and "A" not in df.columns:
            db_info = self.db.query_ions(df["ion_name"].astype(str).tolist(), allow_new=True)
            db_info = db_info.drop(columns=["ion_name"]).reset_index(drop=True)
            df = pd.concat([df, db_info], axis=1)

        res = self.result
        xmin, xmax = res.domain
        cheb_obj = Chebyshev(res.coeffs, domain=res.domain)

        f = df["freq"].to_numpy(dtype=float)
        sig_f = df["sig_freq"].to_numpy(dtype=float)
        x_scaled = (2.0 * f - (xmax + xmin)) / (xmax - xmin)

        # 1. 质荷比拟合值与三项误差拆分
        mq_fit = cheb_obj(f)
        T = cheb.chebvander(x_scaled, res.deg)
        var_param = np.einsum("ij,jk,ik->i", T, res.cov, T)
        dmq_df = self._eval_derivative(res.coeffs, res.domain, f)
        var_f = (dmq_df * sig_f) ** 2

        sig_mq_stat = np.sqrt(np.maximum(var_param, 0.0) + var_f)
        sig_mq_sys = np.full_like(f, res.sigma_sys_u if include_sys_err else 0.0)
        sig_mq_tot = np.sqrt(sig_mq_stat ** 2 + sig_mq_sys ** 2)

        df["m_over_q_fit"] = mq_fit
        df["sig_m_over_q_stat"] = sig_mq_stat
        df["sig_m_over_q_sys"] = sig_mq_sys
        df["sig_m_over_q_tot"] = sig_mq_tot

        # 2. 转换为中性原子过剩质量 ME 及三项误差 (keV)
        q = df["q"].to_numpy(dtype=float)
        A = df["A"].to_numpy(dtype=float)
        be_removed = df["be_removed_kev"].to_numpy(dtype=float)

        m_ion_kev = mq_fit * q * U_TO_KEV
        m_atom_kev = m_ion_kev + q * M_E_KEV - be_removed
        me_fit_kev = m_atom_kev - A * U_TO_KEV

        sig_me_stat_kev = sig_mq_stat * q * U_TO_KEV
        sig_me_sys_kev = sig_mq_sys * q * U_TO_KEV
        sig_me_tot_kev = sig_mq_tot * q * U_TO_KEV

        df["me_fit_kev"] = me_fit_kev
        df["sig_me_stat_kev"] = sig_me_stat_kev
        df["sig_me_sys_kev"] = sig_me_sys_kev
        df["sig_me_tot_kev"] = sig_me_tot_kev

        # 3. 与 AME 文献值对比（同时计算不含/含系统误差的 pull_stat 与 pull）
        me_lit = df["me_lit_kev"].to_numpy(dtype=float)
        sig_me_lit = df["sig_me_lit_kev"].to_numpy(dtype=float)

        diff_me = me_fit_kev - me_lit
        tot_sig_stat = np.sqrt(sig_me_stat_kev ** 2 + sig_me_lit ** 2)
        tot_sig_all = np.sqrt(sig_me_tot_kev ** 2 + sig_me_lit ** 2)

        pull_stat = np.where(np.isfinite(diff_me) & (tot_sig_stat > 0), diff_me / tot_sig_stat, np.nan)
        pull = np.where(np.isfinite(diff_me) & (tot_sig_all > 0), diff_me / tot_sig_all, np.nan)
        consist = np.where(
            (df["source"] != "new") & np.isfinite(pull),
            np.abs(pull) <= pull_threshold,
            False,
        )

        df["diff_me_kev"] = diff_me
        df["pull_stat"] = pull_stat
        df["pull"] = pull
        df["consist_lit_value"] = consist

        if "std_ion_name" in df.columns:
            df["ion_name"] = df["std_ion_name"]
            df = df.drop(columns=["std_ion_name"])

        if output_csv:
            df.to_csv(output_csv, index=False)

        return df

    def leave_one_out_check(self) -> pd.DataFrame:
        if self.result is None:
            raise RuntimeError("请先调用 fit() 完成拟合。")

        ref_df = self.result.ref_df.reset_index(drop=True)
        records = []
        for i in range(len(ref_df)):
            train_df = ref_df.drop(index=i)
            test_df = ref_df.iloc[[i]]
            sub_cal = IMSMassCalibrator(db=None)
            sub_cal.fit(train_df, deg=self.result.deg, estimate_sys_err=False)
            pred = sub_cal.predict(test_df, include_sys_err=False)
            records.append({
                "ion_name": pred["ion_name"].iloc[0],
                "freq": pred["freq"].iloc[0],
                "loocv_diff_kev": pred["diff_me_kev"].iloc[0],
                "loocv_sig_kev": pred["sig_me_stat_kev"].iloc[0],
                "loocv_pull": pred["pull"].iloc[0],
            })
        return pd.DataFrame(records)

    def plot_residuals(self, ax=None, show_loocv: bool = True):
        """绘制参考核残差及 LOOCV 验证图（标题展示 χ²_raw/dof，误差棒不含 σ_sys）"""
        if self.result is None:
            raise RuntimeError("请先调用 fit() 完成拟合。")

        created_fig = ax is None
        if created_fig:
            fig, ax = plt.subplots(figsize=(7, 4.5))
        else:
            fig = ax.figure

        res = self.result
        df = res.ref_df
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.errorbar(
            df["freq"], df["res_kev"], yerr=df["sig_stat_kev"],
            fmt="o", color="tab:blue", capsize=4, label="Fit residual (stat+lit)"
        )

        if show_loocv and len(df) >= res.deg + 3:
            loo = self.leave_one_out_check()
            ax.errorbar(
                loo["freq"], loo["loocv_diff_kev"], yerr=loo["loocv_sig_kev"],
                fmt="s", color="tab:orange", capsize=3, alpha=0.85, label="LOOCV (stat+prop)"
            )

        name_col = "std_ion_name" if "std_ion_name" in df.columns else "ion_name"
        for _, row in df.iterrows():
            ax.annotate(
                row[name_col], (row["freq"], row["res_kev"]),
                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8
            )

        sys_kev_str = _format_sys_kev_range(df["q"].to_numpy(dtype=float), res.sigma_sys_u)
        if res.sigma_sys_u > 0:
            info_txt = f"σ_sys = {res.sigma_sys_u:.3e} u/e ({sys_kev_str})\n(not included in error bars)"
        else:
            info_txt = "σ_sys = 0"
        ax.text(
            0.02, 0.96, info_txt, transform=ax.transAxes,
            va="top", ha="left", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.85),
        )

        ax.set_xlabel("Revolution Frequency f [Hz]")
        ax.set_ylabel("Residual (Fit - Lit) [keV]")
        ax.set_title(
            f"Chebyshev (deg={res.deg})\n"
            f"χ²_raw/dof = {res.chi2_raw:.2f}/{res.dof} ({res.reduced_chi2_raw:.2f})",
            fontsize=10,
        )
        ax.legend(loc="best")
        ax.grid(True, linestyle=":", alpha=0.6)
        if created_fig:
            fig.tight_layout()
        return fig


# =====================================================================
# 方法二：基于平均 (Bρ, C) 物理原理公式的刻度 (BrhoCMassCalibrator)
# =====================================================================

@dataclass
class BrhoCFitResult:
    brho: float                 # 平均磁刚度 (T·m)
    sig_brho: float             # Bρ 误差 (T·m)
    C: float                    # 平均轨道周长 (m)
    sig_C: float                # C 误差 (m)
    corr_brho_C: float          # Bρ 与 C 的相关系数
    cov: np.ndarray             # 2x2 协方差矩阵
    chi2_raw: float             # 未加系统误差前的原始 chi2
    reduced_chi2_raw: float     # 未加系统误差前的原始 reduced chi2
    chi2: float                 # 加入系统误差后的 chi2
    dof: int
    reduced_chi2: float
    sigma_sys_u: float          # 系统误差 (u/e)
    ref_df: pd.DataFrame        # 含残差的参考核表


class BrhoCMassCalibrator:
    """
    基于平均 (Bρ, C) 物理关系的储存环质量刻度器。
    模型: m/q = (Bρ / K) * sqrt(1 / (C^2 * f^2) - 1 / c^2)
    输出误差拆分为：统计+传递误差 (stat)、系统误差 (sys)、总误差 (tot)。
    """

    def __init__(self, db: Optional[IonDatabase] = None):
        self.db = db
        self.result: Optional[BrhoCFitResult] = None

    @staticmethod
    def _model_and_derivs(f: np.ndarray, brho: float, C: float):
        """计算 m/q (u/e) 及其对 Bρ, C, f 的解析偏导数"""
        inv_v2 = 1.0 / ((C * f) ** 2)
        term = inv_v2 - 1.0 / (C_LIGHT ** 2)
        if np.any(term <= 0):
            raise ValueError("出现超光速非物理区域 (C * f >= c)，请检查频率或轨道周长。")

        S = np.sqrt(term)
        mq = (brho / U_OVER_E_SI) * S
        dmq_dbrho = S / U_OVER_E_SI
        dmq_dC = -(brho / U_OVER_E_SI) / (S * (C ** 3) * (f ** 2))
        dmq_df = -(brho / U_OVER_E_SI) / (S * (C ** 2) * (f ** 3))
        return mq, dmq_dbrho, dmq_dC, dmq_df

    @staticmethod
    def _initial_guess(f: np.ndarray, mq_lit: np.ndarray):
        """利用 1/f^2 = (C/Bρ)^2 * (m/q * K)^2 + C^2/c^2 自动估算初值"""
        X = (mq_lit * U_OVER_E_SI) ** 2
        Y = 1.0 / (f ** 2)
        slope, intercept = np.polyfit(X, Y, 1)

        f_max = np.max(f)
        if slope > 0 and intercept > 0:
            C0 = C_LIGHT * np.sqrt(intercept)
            brho0 = C0 / np.sqrt(slope)
            if C0 * f_max < 0.999 * C_LIGHT:
                return float(brho0), float(C0)

        beta0 = 0.7
        gamma0 = 1.0 / np.sqrt(1.0 - beta0 ** 2)
        C0 = beta0 * C_LIGHT / np.mean(f)
        brho0 = np.mean(mq_lit) * U_OVER_E_SI * gamma0 * beta0 * C_LIGHT
        return float(brho0), float(C0)

    def _fit_once(
        self,
        f: np.ndarray,
        sig_f: np.ndarray,
        mq_lit: np.ndarray,
        sig_mq_lit: np.ndarray,
        sigma_sys_u: float = 0.0,
        max_iter: int = 8,
    ):
        brho, C = self._initial_guess(f, mq_lit)
        c_upper = (C_LIGHT / np.max(f)) * (1.0 - 1e-7)

        _, _, _, dmq_df = self._model_and_derivs(f, brho, C)
        sig_eff = np.sqrt(sig_mq_lit ** 2 + (dmq_df * sig_f) ** 2 + sigma_sys_u ** 2)

        cov = None
        for _ in range(max_iter):
            def residuals(params):
                b, c_len = params
                mq_pred, _, _, _ = self._model_and_derivs(f, b, c_len)
                return (mq_pred - mq_lit) / sig_eff

            def jacobian(params):
                b, c_len = params
                _, d_b, d_c, _ = self._model_and_derivs(f, b, c_len)
                return np.column_stack([d_b / sig_eff, d_c / sig_eff])

            opt = least_squares(
                residuals,
                x0=[brho, C],
                jac=jacobian,
                bounds=([1e-4, 1.0], [np.inf, c_upper]),
                method="trf",
                ftol=1e-14,
                xtol=1e-14,
                gtol=1e-14,
            )
            brho_new, C_new = float(opt.x[0]), float(opt.x[1])
            _, _, _, dmq_df = self._model_and_derivs(f, brho_new, C_new)
            sig_eff = np.sqrt(sig_mq_lit ** 2 + (dmq_df * sig_f) ** 2 + sigma_sys_u ** 2)

            if abs(brho_new - brho) / brho < 1e-12 and abs(C_new - C) / C < 1e-12:
                brho, C = brho_new, C_new
                J = jacobian([brho, C])
                cov = np.linalg.inv(J.T @ J)
                break
            brho, C = brho_new, C_new
        else:
            J = jacobian([brho, C])
            cov = np.linalg.inv(J.T @ J)

        mq_fit, _, _, dmq_df = self._model_and_derivs(f, brho, C)
        sig_stat = np.sqrt(sig_mq_lit ** 2 + (dmq_df * sig_f) ** 2)
        chi2 = float(np.sum(((mq_fit - mq_lit) / sig_eff) ** 2))
        return brho, C, cov, chi2, sig_stat, sig_eff, mq_fit

    def fit(self, ref_input: pd.DataFrame, estimate_sys_err: bool = True) -> BrhoCFitResult:
        df = ref_input.copy().reset_index(drop=True)
        if self.db is not None and "m_over_q_lit" not in df.columns:
            db_info = self.db.query_ions(df["ion_name"].astype(str).tolist(), allow_new=False)
            db_info = db_info.drop(columns=["ion_name"]).reset_index(drop=True)
            df = pd.concat([df, db_info], axis=1)

        n = len(df)
        dof = n - 2
        if dof <= 0:
            raise ValueError(f"(Bρ, C) 拟合至少需要 3 个参考离子（当前仅 {n} 个）。")

        f = df["freq"].to_numpy(dtype=float)
        sig_f = df["sig_freq"].to_numpy(dtype=float)
        mq_lit = df["m_over_q_lit"].to_numpy(dtype=float)
        sig_mq_lit = df["sig_m_over_q_lit"].to_numpy(dtype=float)

        brho, C, cov, chi2_raw, sig_stat, sig_eff, mq_fit = self._fit_once(
            f, sig_f, mq_lit, sig_mq_lit, 0.0
        )
        chi2 = chi2_raw
        sigma_sys_u = 0.0

        if estimate_sys_err and (chi2_raw / dof) > 1.0:
            def obj(s_sys):
                _, _, _, c2, _, _, _ = self._fit_once(f, sig_f, mq_lit, sig_mq_lit, s_sys)
                return c2 / dof - 1.0

            upper = max(float(np.std(mq_fit - mq_lit)) * 5.0, 1e-4)
            while obj(upper) > 0:
                upper *= 2.0
            sigma_sys_u = float(brentq(obj, 0.0, upper, xtol=1e-12))
            brho, C, cov, chi2, sig_stat, sig_eff, mq_fit = self._fit_once(
                f, sig_f, mq_lit, sig_mq_lit, sigma_sys_u
            )

        sig_brho = float(np.sqrt(cov[0, 0]))
        sig_C = float(np.sqrt(cov[1, 1]))
        corr = float(cov[0, 1] / (sig_brho * sig_C))

        q = df["q"].to_numpy(dtype=float)
        df["m_over_q_fit"] = mq_fit
        df["res_kev"] = (mq_fit - mq_lit) * q * U_TO_KEV
        df["sig_stat_kev"] = sig_stat * q * U_TO_KEV      # 仅文献+频率统计误差（用于绘图误差棒）
        df["sig_sys_kev"] = sigma_sys_u * q * U_TO_KEV    # 系统误差
        df["sig_eff_kev"] = sig_eff * q * U_TO_KEV        # 总有效误差

        self.result = BrhoCFitResult(
            brho=brho,
            sig_brho=sig_brho,
            C=C,
            sig_C=sig_C,
            corr_brho_C=corr,
            cov=cov,
            chi2_raw=chi2_raw,
            reduced_chi2_raw=chi2_raw / dof,
            chi2=chi2,
            dof=dof,
            reduced_chi2=chi2 / dof,
            sigma_sys_u=sigma_sys_u,
            ref_df=df,
        )
        return self.result

    def predict(
        self,
        ions_input: pd.DataFrame,
        output_csv: Optional[str] = None,
        include_sys_err: bool = True,
        pull_threshold: float = 2.0,
    ) -> pd.DataFrame:
        if self.result is None:
            raise RuntimeError("请先调用 fit() 完成拟合。")

        df = ions_input.copy().reset_index(drop=True)
        if self.db is not None and "A" not in df.columns:
            db_info = self.db.query_ions(df["ion_name"].astype(str).tolist(), allow_new=True)
            db_info = db_info.drop(columns=["ion_name"]).reset_index(drop=True)
            df = pd.concat([df, db_info], axis=1)

        res = self.result
        f = df["freq"].to_numpy(dtype=float)
        sig_f = df["sig_freq"].to_numpy(dtype=float)

        mq_fit, d_b, d_c, d_f = self._model_and_derivs(f, res.brho, res.C)

        # 完整协方差传递（包含 2 * d_b * d_c * Cov(Bρ, C) 交叉项）
        G = np.column_stack([d_b, d_c])
        var_param = np.einsum("ij,jk,ik->i", G, res.cov, G)
        var_f = (d_f * sig_f) ** 2

        sig_mq_stat = np.sqrt(np.maximum(var_param, 0.0) + var_f)
        sig_mq_sys = np.full_like(f, res.sigma_sys_u if include_sys_err else 0.0)
        sig_mq_tot = np.sqrt(sig_mq_stat ** 2 + sig_mq_sys ** 2)

        df["m_over_q_fit"] = mq_fit
        df["sig_m_over_q_stat"] = sig_mq_stat
        df["sig_m_over_q_sys"] = sig_mq_sys
        df["sig_m_over_q_tot"] = sig_mq_tot

        # 转换为中性原子过剩质量 ME 及三项误差 (keV)
        q = df["q"].to_numpy(dtype=float)
        A = df["A"].to_numpy(dtype=float)
        be_removed = df["be_removed_kev"].to_numpy(dtype=float)

        m_ion_kev = mq_fit * q * U_TO_KEV
        m_atom_kev = m_ion_kev + q * M_E_KEV - be_removed
        me_fit_kev = m_atom_kev - A * U_TO_KEV

        sig_me_stat_kev = sig_mq_stat * q * U_TO_KEV
        sig_me_sys_kev = sig_mq_sys * q * U_TO_KEV
        sig_me_tot_kev = sig_mq_tot * q * U_TO_KEV

        df["me_fit_kev"] = me_fit_kev
        df["sig_me_stat_kev"] = sig_me_stat_kev
        df["sig_me_sys_kev"] = sig_me_sys_kev
        df["sig_me_tot_kev"] = sig_me_tot_kev

        # 与 AME 文献值对比（同时计算不含/含系统误差的 pull_stat 与 pull）
        me_lit = df["me_lit_kev"].to_numpy(dtype=float)
        sig_me_lit = df["sig_me_lit_kev"].to_numpy(dtype=float)

        diff_me = me_fit_kev - me_lit
        tot_sig_stat = np.sqrt(sig_me_stat_kev ** 2 + sig_me_lit ** 2)
        tot_sig_all = np.sqrt(sig_me_tot_kev ** 2 + sig_me_lit ** 2)

        pull_stat = np.where(np.isfinite(diff_me) & (tot_sig_stat > 0), diff_me / tot_sig_stat, np.nan)
        pull = np.where(np.isfinite(diff_me) & (tot_sig_all > 0), diff_me / tot_sig_all, np.nan)
        consist = np.where(
            (df["source"] != "new") & np.isfinite(pull),
            np.abs(pull) <= pull_threshold,
            False,
        )

        df["diff_me_kev"] = diff_me
        df["pull_stat"] = pull_stat
        df["pull"] = pull
        df["consist_lit_value"] = consist

        if "std_ion_name" in df.columns:
            df["ion_name"] = df["std_ion_name"]
            df = df.drop(columns=["std_ion_name"])

        if output_csv:
            df.to_csv(output_csv, index=False)

        return df

    def leave_one_out_check(self) -> pd.DataFrame:
        if self.result is None:
            raise RuntimeError("请先调用 fit() 完成拟合。")

        ref_df = self.result.ref_df.reset_index(drop=True)
        records = []
        for i in range(len(ref_df)):
            train_df = ref_df.drop(index=i)
            test_df = ref_df.iloc[[i]]
            sub_cal = BrhoCMassCalibrator(db=None)
            sub_cal.fit(train_df, estimate_sys_err=False)
            pred = sub_cal.predict(test_df, include_sys_err=False)
            records.append({
                "ion_name": pred["ion_name"].iloc[0],
                "freq": pred["freq"].iloc[0],
                "loocv_diff_kev": pred["diff_me_kev"].iloc[0],
                "loocv_sig_kev": pred["sig_me_stat_kev"].iloc[0],
                "loocv_pull": pred["pull"].iloc[0],
            })
        return pd.DataFrame(records)

    def plot_residuals(self, ax=None, show_loocv: bool = True):
        """绘制参考核残差及 LOOCV 验证图（标题展示带误差的 Bρ, C 与 χ²_raw/dof，误差棒不含 σ_sys）"""
        if self.result is None:
            raise RuntimeError("请先调用 fit() 完成拟合。")

        created_fig = ax is None
        if created_fig:
            fig, ax = plt.subplots(figsize=(7, 4.5))
        else:
            fig = ax.figure

        res = self.result
        df = res.ref_df
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0)
        ax.errorbar(
            df["freq"], df["res_kev"], yerr=df["sig_stat_kev"],
            fmt="o", color="tab:blue", capsize=4, label="Fit residual (stat+lit)"
        )

        if show_loocv and len(df) >= 4:
            loo = self.leave_one_out_check()
            ax.errorbar(
                loo["freq"], loo["loocv_diff_kev"], yerr=loo["loocv_sig_kev"],
                fmt="s", color="tab:orange", capsize=3, alpha=0.85, label="LOOCV (stat+prop)"
            )

        name_col = "std_ion_name" if "std_ion_name" in df.columns else "ion_name"
        for _, row in df.iterrows():
            ax.annotate(
                row[name_col], (row["freq"], row["res_kev"]),
                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8
            )

        sys_kev_str = _format_sys_kev_range(df["q"].to_numpy(dtype=float), res.sigma_sys_u)
        if res.sigma_sys_u > 0:
            info_txt = f"σ_sys = {res.sigma_sys_u:.3e} u/e ({sys_kev_str})\n(not included in error bars)"
        else:
            info_txt = "σ_sys = 0"
        ax.text(
            0.02, 0.96, info_txt, transform=ax.transAxes,
            va="top", ha="left", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.85),
        )

        brho_str = _format_val_err(res.brho, res.sig_brho)
        c_str = _format_val_err(res.C, res.sig_C)
        ax.set_xlabel("Revolution Frequency f [Hz]")
        ax.set_ylabel("Residual (Fit - Lit) [keV]")
        ax.set_title(
            f"(Bρ, C) Fit | Bρ = {brho_str} T·m, C = {c_str} m\n"
            f"χ²_raw/dof = {res.chi2_raw:.2f}/{res.dof} ({res.reduced_chi2_raw:.2f})",
            fontsize=10,
        )
        ax.legend(loc="best")
        ax.grid(True, linestyle=":", alpha=0.6)
        if created_fig:
            fig.tight_layout()
        return fig
