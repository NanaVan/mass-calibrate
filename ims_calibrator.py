#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import sqlite3, re
from dataclasses import dataclass
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from numpy.polynomial import Chebyshev, chebyshev as cheb
from scipy.optimize import brentq, least_squares

# 物理常数 (CODATA / AME2020)
ME_U = 5.485799090441e-4       # 电子质量 (u)
KEV_TO_U = 1.07354410083e-6    # 1 keV 对应的 u
U_TO_KEV = 1.0 / KEV_TO_U      # 1 u 对应的 keV (≈ 931494.10372)
M_E_KEV = ME_U * U_TO_KEV      # 电子质量 (keV)

C_LIGHT = 299792458.0                # 光速 (m/s, 精确值)
U_TO_KG = 1.66053906892e-27          # 原子质量单位 (kg)
E_CHARGE = 1.602176634e-19           # 元电荷 (C, 精确值)
U_OVER_E_SI = U_TO_KG / E_CHARGE     # 1 u/e 对应的 kg/C (即 T·m·s/m)

@dataclass
class FitResult:
    """封装单次拟合的完整结果，便于传递和 GUI 展示"""
    deg: int
    coeffs: np.ndarray
    perr: np.ndarray
    cov: np.ndarray
    domain: np.ndarray
    chi2: float
    dof: int
    reduced_chi2: float
    sigma_sys_u: float        # 系统误差 (u/e)
    ref_df: pd.DataFrame      # 包含残差、误差等诊断信息的参考核表

class IonDatabase:
    """对接 ionic_data.db (表名: IONICDATA)，支持 '208Pb81(0)+' 格式及新核素回退查询"""

    # 匹配格式: 208Pb81(0)+ 或 208Pb81(0)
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
                        "source": source,          # 'measured' 或 'estimated'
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
                    # 回退查询：仅用 (ELEMENT, Q) 获取 Z 和电子结合能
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
                        "source": "new",           # 标记为新核素/新同核异能态
                        "m_over_q_lit": np.nan,
                        "sig_m_over_q_lit": np.nan,
                        "me_lit_kev": np.nan,
                        "sig_me_lit_kev": np.nan,
                        "be_removed_kev": be_kev,
                    })

        return pd.DataFrame(records)

class IMSMassCalibrator:
    """
    储存环等时性质量测量（IMS）多项式刻度核心类
    """
    def __init__(self, db: Optional[IonDatabase] = None):
        self.db = db
        self.result: Optional[FitResult] = None

    @staticmethod
    def _cheb_wls(
        f: np.ndarray,
        y: np.ndarray,
        sigma_y: np.ndarray,
        deg: int,
        domain: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """底层加权切比雪夫最小二乘，返回 (coeffs, cov, chi2)"""
        xmin, xmax = domain
        x_scaled = (2.0 * f - (xmax + xmin)) / (xmax - xmin)
        T = cheb.chebvander(x_scaled, deg)

        w = 1.0 / sigma_y
        T_w = T * w[:, None]
        y_w = y * w

        coeffs, _, _, _ = np.linalg.lstsq(T_w, y_w, rcond=None)
        cov = np.linalg.inv(T_w.T @ T_w)

        y_fit = T @ coeffs
        chi2 = float(np.sum(((y - y_fit) / sigma_y) ** 2))
        return coeffs, cov, chi2

    @staticmethod
    def _eval_derivative(coeffs: np.ndarray, domain: np.ndarray, f: np.ndarray) -> np.ndarray:
        """计算 d(m/q)/df"""
        xmin, xmax = domain
        x_scaled = (2.0 * f - (xmax + xmin)) / (xmax - xmin)
        d_cheb = Chebyshev(coeffs, domain=[-1.0, 1.0]).deriv()
        return d_cheb(x_scaled) * (2.0 / (xmax - xmin))

    def _fit_core(
        self,
        f: np.ndarray,
        sig_f: np.ndarray,
        mq: np.ndarray,
        sig_mq: np.ndarray,
        deg: int,
        sigma_sys_u: float = 0.0,
        max_iter: int = 10,
        tol: float = 1e-12
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray]:
        """迭代有效方差拟合"""
        domain = np.array([np.min(f), np.max(f)], dtype=float)
        if domain[0] == domain[1]:
            raise ValueError("参考离子频率全部相同，无法进行拟合。")

        # 初始拟合：仅用 m/q 文献误差（或等权）估算初始斜率
        sig_init = np.where(sig_mq > 0, sig_mq, 1e-6)
        coeffs, cov, chi2 = self._cheb_wls(f, mq, sig_init, deg, domain)

        sig_eff = sig_init.copy()
        for _ in range(max_iter):
            dmq_df = self._eval_derivative(coeffs, domain, f)
            sig_eff = np.sqrt(sig_mq**2 + (dmq_df * sig_f)**2 + sigma_sys_u**2)
            new_coeffs, cov, chi2 = self._cheb_wls(f, mq, sig_eff, deg, domain)
            if np.max(np.abs(new_coeffs - coeffs)) < tol:
                coeffs = new_coeffs
                break
            coeffs = new_coeffs

        return coeffs, cov, domain, chi2, sig_eff

    def fit(
        self,
        ref_input: pd.DataFrame,
        deg: int = 2,
        estimate_sys_err: bool = True
    ) -> FitResult:
        """
        执行参考离子多项式拟合。

        Parameters
        ----------
        ref_input : pd.DataFrame
            必须包含列: ['ion_name', 'freq', 'sig_freq']。
            如果未绑定 IonDatabase，也可直接包含 ['m_over_q_lit', 'sig_m_over_q_lit', 'q']。
        deg : int
            多项式阶数（建议参考核数 N 满足 N - deg - 1 >= 2）。
        estimate_sys_err : bool
            当 reduced_chi2 > 1 时，是否自动求解系统误差 sigma_sys 使 reduced_chi2 == 1。
        """
        df = ref_input.copy()
        if self.db is not None and "m_over_q_lit" not in df.columns:
            db_info = self.db.query_ions(df["ion_name"].tolist())
            df = df.merge(db_info, on="ion_name", how="left")

        N = len(df)
        dof = N - (deg + 1)
        if dof <= 0:
            raise ValueError(f"自由度不足: 参考离子数 N={N}，阶数 deg={deg} (至少需要 {deg + 2} 个点)")

        f = df["freq"].to_numpy(dtype=float)
        sig_f = df["sig_freq"].to_numpy(dtype=float)
        mq = df["m_over_q_lit"].to_numpy(dtype=float)
        sig_mq = df["sig_m_over_q_lit"].to_numpy(dtype=float)

        # 1. 不含系统误差的初次拟合
        coeffs, cov, domain, chi2, sig_eff = self._fit_core(f, sig_f, mq, sig_mq, deg, sigma_sys_u=0.0)
        reduced_chi2 = chi2 / dof
        sigma_sys_u = 0.0

        # 2. 若 reduced_chi2 > 1 且开启系统误差评估，求解使 chi2/dof == 1 的 sigma_sys
        if estimate_sys_err and reduced_chi2 > 1.0:
            def obj(s_sys):
                _, _, _, c2, _ = self._fit_core(f, sig_f, mq, sig_mq, deg, sigma_sys_u=s_sys)
                return c2 / dof - 1.0

            # 寻找上界
            upper = max(np.std(mq - Chebyshev(coeffs, domain=domain)(f)) * 5.0, 1e-6)
            while obj(upper) > 0:
                upper *= 2.0
            sigma_sys_u = float(brentq(obj, 0.0, upper))
            coeffs, cov, domain, chi2, sig_eff = self._fit_core(f, sig_f, mq, sig_mq, deg, sigma_sys_u=sigma_sys_u)
            reduced_chi2 = chi2 / dof

        # 3. 计算参考核的拟合值与残差
        cheb_obj = Chebyshev(coeffs, domain=domain)
        mq_fit = cheb_obj(f)
        resid_u = mq_fit - mq

        df["m_over_q_fit"] = mq_fit
        df["resid_u"] = resid_u
        df["sig_eff_u"] = sig_eff
        if "q" in df.columns:
            df["resid_kev"] = resid_u * df["q"] * U_TO_KEV
            df["sig_eff_kev"] = sig_eff * df["q"] * U_TO_KEV

        self.result = FitResult(
            deg=deg,
            coeffs=coeffs,
            perr=np.sqrt(np.diag(cov)),
            cov=cov,
            domain=domain,
            chi2=chi2,
            dof=dof,
            reduced_chi2=reduced_chi2,
            sigma_sys_u=sigma_sys_u,
            ref_df=df
        )
        return self.result

    def leave_one_out_check(self) -> pd.DataFrame:
        """
        留一法交叉验证（LOOCV）：每次剔除一个参考离子重新拟合，
        检验该离子的预测偏差与不确定度，用于评估外推/内插可靠性。
        """
        if self.result is None:
            raise RuntimeError("请先调用 fit() 完成拟合。")

        df = self.result.ref_df
        deg = self.result.deg
        if len(df) - 1 <= deg + 1:
            raise ValueError("参考离子数太少，无法执行留一法验证。")

        records = []
        for i in range(len(df)):
            sub_df = df.drop(df.index[i])
            target = df.iloc[[i]]

            sub_cal = IMSMassCalibrator(db=None)
            sub_cal.fit(sub_df, deg=deg, estimate_sys_err=False)
            pred = sub_cal.predict(target, include_sys_err=False).iloc[0]

            diff_u = pred["m_over_q_fit"] - target["m_over_q_lit"].values[0]
            tot_sig_u = np.sqrt(pred["sig_m_over_q_fit"]**2 + target["sig_m_over_q_lit"].values[0]**2)
            q = target["q"].values[0] if "q" in target.columns else 1.0

            records.append({
                "ion_name": target["ion_name"].values[0],
                "freq": target["freq"].values[0],
                "loo_diff_kev": diff_u * q * U_TO_KEV,
                "loo_sig_kev": tot_sig_u * q * U_TO_KEV,
                "z_score": diff_u / tot_sig_u,
            })
        return pd.DataFrame(records)

    def predict(
        self,
        ions_input: pd.DataFrame,
        output_csv: Optional[str] = None,
        include_sys_err: bool = True,
        pull_threshold: float = 1.0
    ) -> pd.DataFrame:
        """
        预测目标离子质量，计算 Pull 值并判断与 AME 文献值的一致性。
        """
        if self.result is None:
            raise RuntimeError("请先调用 fit() 完成拟合。")

        df = ions_input.copy()
        if self.db is not None and "A" not in df.columns:
            db_info = self.db.query_ions(df["ion_name"].tolist(), allow_new=True)
            df = df.merge(db_info, on="ion_name", how="left")

        res = self.result
        xmin, xmax = res.domain
        cheb_obj = Chebyshev(res.coeffs, domain=res.domain)

        f = df["freq"].to_numpy(dtype=float)
        sig_f = df["sig_freq"].to_numpy(dtype=float)
        x_scaled = (2.0 * f - (xmax + xmin)) / (xmax - xmin)

        # 1. 质荷比拟合值与误差传递
        mq_fit = cheb_obj(f)
        T = cheb.chebvander(x_scaled, res.deg)
        var_param = np.einsum("ij,jk,ik->i", T, res.cov, T)
        dmq_df = self._eval_derivative(res.coeffs, res.domain, f)
        var_f = (dmq_df * sig_f) ** 2
        var_sys = (res.sigma_sys_u ** 2) if include_sys_err else 0.0
        sig_mq_fit = np.sqrt(var_param + var_f + var_sys)

        df["m_over_q_fit"] = mq_fit
        df["sig_m_over_q_fit"] = sig_mq_fit

        # 2. 转换为中性原子过剩质量 ME (keV)
        q = df["q"].to_numpy(dtype=float)
        A = df["A"].to_numpy(dtype=float)
        be_removed = df["be_removed_kev"].to_numpy(dtype=float)

        m_ion_kev = mq_fit * q * U_TO_KEV
        m_atom_kev = m_ion_kev + q * M_E_KEV - be_removed
        me_fit_kev = m_atom_kev - A * U_TO_KEV
        sig_me_fit_kev = sig_mq_fit * q * U_TO_KEV

        df["me_fit_kev"] = me_fit_kev
        df["sig_me_fit_kev"] = sig_me_fit_kev

        # 3. 与 AME 文献值对比 (diff, pull, consist_lit_value)
        me_lit = df["me_lit_kev"].to_numpy(dtype=float)
        sig_me_lit = df["sig_me_lit_kev"].to_numpy(dtype=float)

        diff_me = me_fit_kev - me_lit
        tot_sig = np.sqrt(sig_me_fit_kev**2 + sig_me_lit**2)
        pull = np.where(np.isfinite(diff_me) & (tot_sig > 0), diff_me / tot_sig, np.nan)

        # source 为 'new' 时 diff/pull 为 NaN，consist_lit_value 自动为 False
        consist = np.where(
            (df["source"] != "new") & np.isfinite(pull),
            np.abs(pull) <= pull_threshold,
            False
        )

        df["diff_me_kev"] = diff_me
        df["pull"] = pull
        df["consist_lit_value"] = consist

        # 整理输出列顺序（用标准化的离子名）
        if "std_ion_name" in df.columns:
            df["ion_name"] = df["std_ion_name"]
            df = df.drop(columns=["std_ion_name"])

        if output_csv:
            df.to_csv(output_csv, index=False)

        return df

    def plot_residuals(
        self,
        ax: Optional[plt.Axes] = None,
        show_loocv: bool = False
    ) -> plt.Figure:
        """
        绘制参考离子拟合偏差图（单位: keV），返回 matplotlib Figure 对象便于 GUI 嵌入。
        """
        if self.result is None:
            raise RuntimeError("请先调用 fit() 完成拟合。")

        df = self.result.ref_df
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 4.5))
        else:
            fig = ax.figure

        y_col = "resid_kev" if "resid_kev" in df.columns else "resid_u"
        e_col = "sig_eff_kev" if "sig_eff_kev" in df.columns else "sig_eff_u"
        ylabel = "Residual (Fit - Lit) [keV]" if y_col == "resid_kev" else "Residual [u/e]"

        ax.axhline(0, color="gray", linestyle="--", linewidth=1)
        ax.errorbar(
            df["freq"], df[y_col], yerr=df[e_col],
            fmt="o", capsize=4, label=f"Fit Residuals (deg={self.result.deg})"
        )

        # 标注离子名称
        for _, row in df.iterrows():
            ax.annotate(
                row["ion_name"],
                (row["freq"], row[y_col]),
                textcoords="offset points", xytext=(0, 8),
                ha="center", fontsize=8
            )

        if show_loocv and len(df) - 1 > self.result.deg + 1:
            loo_df = self.leave_one_out_check()
            ax.errorbar(
                loo_df["freq"], loo_df["loo_diff_kev"], yerr=loo_df["loo_sig_kev"],
                fmt="s", alpha=0.7, capsize=4, label="LOOCV Residuals"
            )

        ax.set_xlabel("Revolution Frequency $f$ [Hz]")
        ax.set_ylabel(ylabel)
        ax.set_title(
            f"IMS Mass Calibration Residuals | "
            f"$\\chi^2$/dof = {self.result.chi2:.2f}/{self.result.dof} "
            f"($\\chi^2_\\nu$ = {self.result.reduced_chi2:.2f})"
        )
        ax.legend()
        ax.grid(True, linestyle=":", alpha=0.6)
        fig.tight_layout()
        return fig

@dataclass
class BrhoCFitResult:
    brho: float                 # 平均磁刚度 (T·m)
    sig_brho: float             # Bρ 误差 (T·m)
    C: float                    # 平均轨道周长 (m)
    sig_C: float                # C 误差 (m)
    corr_brho_C: float          # Bρ 与 C 的相关系数
    cov: np.ndarray             # 2x2 协方差矩阵 [[var_Brho, cov], [cov, var_C]]
    chi2: float
    dof: int
    reduced_chi2: float
    sigma_sys_u: float          # 系统误差 (u/e)
    ref_df: pd.DataFrame        # 含残差的参考核表


class BrhoCMassCalibrator:
    """
    基于平均 (Bρ, C) 物理关系的储存环质量刻度器（用于与多项式刻度交叉检验）。
    模型: m/q = (Bρ / K) * sqrt(1 / (C^2 * f^2) - 1 / c^2)
    """

    def __init__(self, db=None):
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
        """
        利用 1/f^2 = (C/Bρ)^2 * (m/q * K)^2 + C^2/c^2 的线性关系自动求初值。
        """
        X = (mq_lit * U_OVER_E_SI) ** 2
        Y = 1.0 / (f ** 2)
        slope, intercept = np.polyfit(X, Y, 1)

        f_max = np.max(f)
        if slope > 0 and intercept > 0:
            C0 = C_LIGHT * np.sqrt(intercept)
            brho0 = C0 / np.sqrt(slope)
            # 防止初值落入 C*f >= c 边界
            if C0 * f_max < 0.999 * C_LIGHT:
                return float(brho0), float(C0)

        # 极端噪声/窄窗下的安全回退初值（假设 beta ~ 0.7）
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
        """执行一次迭代有效方差加权非线性最小二乘拟合"""
        brho, C = self._initial_guess(f, mq_lit)
        c_upper = (C_LIGHT / np.max(f)) * (1.0 - 1e-7)

        # 先估算初始有效误差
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

            # 参数收敛判断
            if abs(brho_new - brho) / brho < 1e-12 and abs(C_new - C) / C < 1e-12:
                brho, C = brho_new, C_new
                J = jacobian([brho, C])
                cov = np.linalg.inv(J.T @ J)
                break
            brho, C = brho_new, C_new
        else:
            J = jacobian([brho, C])
            cov = np.linalg.inv(J.T @ J)

        mq_fit, _, _, _ = self._model_and_derivs(f, brho, C)
        chi2 = float(np.sum(((mq_fit - mq_lit) / sig_eff) ** 2))
        return brho, C, cov, chi2, sig_eff, mq_fit

    def fit(self, ref_input: pd.DataFrame, estimate_sys_err: bool = True) -> BrhoCFitResult:
        """拟合参考离子，求解平均 (Bρ, C) 及其协方差矩阵"""
        df = ref_input.copy()
        if self.db is not None and "m_over_q_lit" not in df.columns:
            db_info = self.db.query_ions(df["ion_name"].tolist(), allow_new=False)
            df = df.merge(db_info, on="ion_name", how="left")

        n = len(df)
        dof = n - 2
        if dof <= 0:
            raise ValueError(f"(Bρ, C) 拟合至少需要 3 个参考离子（当前仅 {n} 个）。")

        f = df["freq"].to_numpy(dtype=float)
        sig_f = df["sig_freq"].to_numpy(dtype=float)
        mq_lit = df["m_over_q_lit"].to_numpy(dtype=float)
        sig_mq_lit = df["sig_m_over_q_lit"].to_numpy(dtype=float)

        brho, C, cov, chi2, sig_eff, mq_fit = self._fit_once(f, sig_f, mq_lit, sig_mq_lit, 0.0)
        sigma_sys_u = 0.0

        # 与多项式刻度一致：仅当 chi2/dof > 1 时估算系统误差使 reduced_chi2 = 1
        if estimate_sys_err and (chi2 / dof) > 1.0:
            def obj(s_sys):
                _, _, _, c2, _, _ = self._fit_once(f, sig_f, mq_lit, sig_mq_lit, s_sys)
                return c2 / dof - 1.0

            upper = max(np.std(mq_fit - mq_lit) * 5.0, 1e-4)
            while obj(upper) > 0:
                upper *= 2.0
            sigma_sys_u = float(brentq(obj, 0.0, upper, xtol=1e-12))
            brho, C, cov, chi2, sig_eff, mq_fit = self._fit_once(
                f, sig_f, mq_lit, sig_mq_lit, sigma_sys_u
            )

        sig_brho = float(np.sqrt(cov[0, 0]))
        sig_C = float(np.sqrt(cov[1, 1]))
        corr = float(cov[0, 1] / (sig_brho * sig_C))

        # 记录参考核拟合残差 (keV)
        q = df["q"].to_numpy(dtype=float)
        df["m_over_q_fit"] = mq_fit
        df["res_kev"] = (mq_fit - mq_lit) * q * U_TO_KEV
        df["sig_eff_kev"] = sig_eff * q * U_TO_KEV

        self.result = BrhoCFitResult(
            brho=brho,
            sig_brho=sig_brho,
            C=C,
            sig_C=sig_C,
            corr_brho_C=corr,
            cov=cov,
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
        """利用拟合得到的 (Bρ, C) 及完整协方差矩阵预测目标离子质量与误差"""
        if self.result is None:
            raise RuntimeError("请先调用 fit() 完成拟合。")

        df = ions_input.copy()
        if self.db is not None and "A" not in df.columns:
            db_info = self.db.query_ions(df["ion_name"].tolist(), allow_new=True)
            df = df.merge(db_info, on="ion_name", how="left")

        res = self.result
        f = df["freq"].to_numpy(dtype=float)
        sig_f = df["sig_freq"].to_numpy(dtype=float)

        mq_fit, d_b, d_c, d_f = self._model_and_derivs(f, res.brho, res.C)

        # 完整协方差传递（包含 2 * d_b * d_c * Cov(Bρ, C) 交叉项）
        G = np.column_stack([d_b, d_c])
        var_param = np.einsum("ij,jk,ik->i", G, res.cov, G)
        var_f = (d_f * sig_f) ** 2
        var_sys = (res.sigma_sys_u ** 2) if include_sys_err else 0.0
        sig_mq_fit = np.sqrt(np.maximum(var_param, 0.0) + var_f + var_sys)

        df["m_over_q_fit"] = mq_fit
        df["sig_m_over_q_fit"] = sig_mq_fit

        # 转换为中性原子过剩质量 ME (keV)
        q = df["q"].to_numpy(dtype=float)
        A = df["A"].to_numpy(dtype=float)
        be_removed = df["be_removed_kev"].to_numpy(dtype=float)

        m_ion_kev = mq_fit * q * U_TO_KEV
        m_atom_kev = m_ion_kev + q * M_E_KEV - be_removed
        me_fit_kev = m_atom_kev - A * U_TO_KEV
        sig_me_fit_kev = sig_mq_fit * q * U_TO_KEV

        df["me_fit_kev"] = me_fit_kev
        df["sig_me_fit_kev"] = sig_me_fit_kev

        # 与 AME 文献值对比
        me_lit = df["me_lit_kev"].to_numpy(dtype=float)
        sig_me_lit = df["sig_me_lit_kev"].to_numpy(dtype=float)

        diff_me = me_fit_kev - me_lit
        tot_sig = np.sqrt(sig_me_fit_kev ** 2 + sig_me_lit ** 2)
        pull = np.where(np.isfinite(diff_me) & (tot_sig > 0), diff_me / tot_sig, np.nan)
        consist = np.where(
            (df["source"] != "new") & np.isfinite(pull),
            np.abs(pull) <= pull_threshold,
            False,
        )

        df["diff_me_kev"] = diff_me
        df["pull"] = pull
        df["consist_lit_value"] = consist

        if "std_ion_name" in df.columns:
            df["ion_name"] = df["std_ion_name"]
            df = df.drop(columns=["std_ion_name"])

        if output_csv:
            df.to_csv(output_csv, index=False)

        return df

    def leave_one_out_check(self) -> pd.DataFrame:
        """留一法交叉验证（LOOCV）"""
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
                "loocv_sig_kev": pred["sig_me_fit_kev"].iloc[0],
                "loocv_pull": pred["pull"].iloc[0],
            })
        return pd.DataFrame(records)

    def plot_residuals(self, ax=None, show_loocv: bool = True):
        """绘制参考核残差及 LOOCV 验证图（兼容 GUI 嵌入）"""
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
            df["freq"], df["res_kev"], yerr=df["sig_eff_kev"],
            fmt="o", color="tab:blue", capsize=4, label="Fit residual"
        )

        if show_loocv and len(df) >= 4:
            loo = self.leave_one_out_check()
            ax.errorbar(
                loo["freq"], loo["loocv_diff_kev"], yerr=loo["loocv_sig_kev"],
                fmt="s", color="tab:orange", capsize=3, alpha=0.85, label="LOOCV"
            )

        name_col = "std_ion_name" if "std_ion_name" in df.columns else "ion_name"
        for _, row in df.iterrows():
            ax.annotate(
                row[name_col], (row["freq"], row["res_kev"]),
                textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8
            )

        ax.set_xlabel("Revolution Frequency f [Hz]")
        ax.set_ylabel("Residual (Fit - Lit) [keV]")
        ax.set_title(
            f"(Bρ, C) Fit | Bρ={res.brho:.6f} T·m, C={res.C:.5f} m | "
            f"χ²/dof={res.chi2:.2f}/{res.dof}, σ_sys={res.sigma_sys_u:.2e} u/e"
        )
        ax.legend()
        ax.grid(True, linestyle=":", alpha=0.6)
        if created_fig:
            fig.tight_layout()
        return fig
