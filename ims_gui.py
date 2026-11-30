#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import sys
import numpy as np
import pandas as pd

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLineEdit, QLabel, QSpinBox, QDoubleSpinBox, QCheckBox,
    QComboBox, QTableWidget, QTableWidgetItem, QFileDialog, QMessageBox,
    QHeaderView, QSplitter
)

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from ims_calibrator import IonDatabase, IMSMassCalibrator, BrhoCMassCalibrator


class IMSCalibrationGUI(QMainWindow):
    COLUMNS = [
        "ion_name",
        "freq",
        "sigma_freq",
        "source",
        "sig_mq_lit (u/e)",
        "me_lit_keV",
        "sigma_me_lit_keV",
        "ref",
        "fit",
        "me_fit_keV",
        "sig_me_stat_keV",
        "sig_me_sys_keV",
        "sig_me_tot_keV",
        "diff_me_keV",
        "pull",
        "consist_lit_value",
    ]
    RESULT_COLS = [
        "me_fit_keV",
        "sig_me_stat_keV",
        "sig_me_sys_keV",
        "sig_me_tot_keV",
        "diff_me_keV",
        "pull",
        "consist_lit_value",
    ]
    COL_IDX = {name: i for i, name in enumerate(COLUMNS)}

    METHOD_CHEB = "cheb"
    METHOD_BRHOC = "brho_c"

    COLOR_REF = QColor(215, 232, 255)   # 浅蓝：参考离子
    COLOR_FIT = QColor(255, 224, 224)   # 浅红：待测/估计离子
    COLOR_NONE = QColor(255, 255, 255)  # 白色：未选中

    def __init__(self, db_path: str = "ionic_data.db"):
        super().__init__()
        self.setWindowTitle("IMS Mass Calibration Tool (PyQt5)")
        self.resize(1580, 920)

        self.db_path = db_path
        self.db = IonDatabase(self.db_path) if os.path.exists(self.db_path) else None
        self.base_df = None
        self._updating_table = False

        self._reset_cache()
        self._init_ui()
        self._check_db_status()

    def _reset_cache(self):
        self.calibrators = {self.METHOD_CHEB: None, self.METHOD_BRHOC: None}
        self.export_dfs = {self.METHOD_CHEB: None, self.METHOD_BRHOC: None}
        self.pred_dfs = {self.METHOD_CHEB: None, self.METHOD_BRHOC: None}
        self.ref_rows_cache = {self.METHOD_CHEB: None, self.METHOD_BRHOC: None}
        self.status_msgs = {self.METHOD_CHEB: "", self.METHOD_BRHOC: ""}

    def _current_method_key(self) -> str:
        return self.METHOD_CHEB if self.combo_method.currentIndex() == 0 else self.METHOD_BRHOC

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        splitter = QSplitter(Qt.Vertical)
        main_layout.addWidget(splitter)

        # ==================== 上半部分：左右两张图 ====================
        plot_widget = QWidget()
        plot_layout = QHBoxLayout(plot_widget)
        plot_layout.setContentsMargins(0, 0, 0, 0)

        # 左图：参考离子残差 + LOOCV
        left_box = QVBoxLayout()
        self.fig_left = Figure(figsize=(6.5, 4.3), dpi=100)
        self.ax_left = self.fig_left.add_subplot(111)
        self.canvas_left = FigureCanvas(self.fig_left)
        self.toolbar_left = NavigationToolbar(self.canvas_left, self)
        left_box.addWidget(self.toolbar_left)
        left_box.addWidget(self.canvas_left)

        # 右图：最终预测偏差图 (diff_me_keV vs freq + AME 灰色阴影)
        right_box = QVBoxLayout()
        self.fig_right = Figure(figsize=(6.5, 4.3), dpi=100)
        self.ax_right = self.fig_right.add_subplot(111)
        self.canvas_right = FigureCanvas(self.fig_right)
        self.toolbar_right = NavigationToolbar(self.canvas_right, self)
        right_box.addWidget(self.toolbar_right)
        right_box.addWidget(self.canvas_right)

        plot_layout.addLayout(left_box, 1)
        plot_layout.addLayout(right_box, 1)
        splitter.addWidget(plot_widget)

        self.canvas_left.mpl_connect("motion_notify_event", lambda e: self._on_mouse_move(e, "Left"))
        self.canvas_right.mpl_connect("motion_notify_event", lambda e: self._on_mouse_move(e, "Right"))

        # ==================== 下半部分：控制栏 + 表格 ====================
        bottom_widget = QWidget()
        bottom_layout = QVBoxLayout(bottom_widget)
        bottom_layout.setContentsMargins(0, 4, 0, 0)

        ctrl_layout = QHBoxLayout()

        self.btn_import = QPushButton("导入表格 (.csv)")
        self.btn_import.clicked.connect(self.import_csv)

        self.edit_path = QLineEdit()
        self.edit_path.setReadOnly(True)
        self.edit_path.setPlaceholderText("尚未导入 CSV 文件...")

        self.btn_db = QPushButton("选择数据库")
        self.btn_db.setToolTip(f"当前数据库: {self.db_path}")
        self.btn_db.clicked.connect(self.select_db)

        ctrl_layout.addWidget(self.btn_import)
        ctrl_layout.addWidget(self.edit_path, 2)
        ctrl_layout.addWidget(self.btn_db)

        ctrl_layout.addWidget(QLabel("方法:"))
        self.combo_method = QComboBox()
        self.combo_method.addItems(["Chebyshev", "(Bρ, C)"])
        self.combo_method.currentIndexChanged.connect(self._on_method_changed)
        ctrl_layout.addWidget(self.combo_method)

        ctrl_layout.addWidget(QLabel("阶数 deg:"))
        self.spin_deg = QSpinBox()
        self.spin_deg.setRange(1, 6)
        self.spin_deg.setValue(3)
        self.spin_deg.valueChanged.connect(self._reset_cache)
        ctrl_layout.addWidget(self.spin_deg)

        ctrl_layout.addWidget(QLabel("Pull阈值:"))
        self.spin_pull = QDoubleSpinBox()
        self.spin_pull.setRange(0.5, 10.0)
        self.spin_pull.setSingleStep(0.5)
        self.spin_pull.setValue(2.0)
        self.spin_pull.valueChanged.connect(self._reset_cache)
        ctrl_layout.addWidget(self.spin_pull)

        self.chk_sys = QCheckBox("评估系统误差")
        self.chk_sys.setChecked(True)
        self.chk_sys.stateChanged.connect(self._reset_cache)
        ctrl_layout.addWidget(self.chk_sys)

        self.btn_fit = QPushButton("拟合")
        self.btn_fit.setStyleSheet("font-weight: bold; padding: 4px 14px;")
        self.btn_fit.clicked.connect(self.run_calibration)
        ctrl_layout.addWidget(self.btn_fit)

        self.btn_save = QPushButton("保存结果 (.csv)")
        self.btn_save.clicked.connect(self.save_csv)
        ctrl_layout.addWidget(self.btn_save)

        bottom_layout.addLayout(ctrl_layout)

        # 数据表格
        self.table = QTableWidget(0, len(self.COLUMNS))
        self.table.setHorizontalHeaderLabels(self.COLUMNS)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.itemChanged.connect(self._on_table_item_changed)
        bottom_layout.addWidget(self.table)

        splitter.addWidget(bottom_widget)
        splitter.setSizes([460, 390])

        # ==================== 底部状态栏 ====================
        self.status_bar = self.statusBar()
        self.coord_label = QLabel("坐标: -")
        self.coord_label.setMinimumWidth(260)
        self.coord_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.status_bar.addPermanentWidget(self.coord_label)

        self._init_empty_plots()

    def _on_method_changed(self):
        method = self._current_method_key()
        self.spin_deg.setEnabled(method == self.METHOD_CHEB)

        if self.pred_dfs[method] is not None:
            self._fill_result_columns(self.pred_dfs[method])
            self._update_plots(method)
            self.status_bar.showMessage(self.status_msgs[method])

    def _init_empty_plots(self):
        self.ax_left.clear()
        self.ax_left.set_title("Reference Ions Residuals & LOOCV")
        self.ax_left.set_xlabel("Revolution Frequency f [Hz]")
        self.ax_left.set_ylabel("Residual (Fit - Lit) [keV]")
        self.ax_left.grid(True, linestyle=":", alpha=0.6)
        self.canvas_left.draw()

        self.ax_right.clear()
        self.ax_right.set_title("Calibration Results (Fit - Lit)")
        self.ax_right.set_xlabel("Revolution Frequency f [Hz]")
        self.ax_right.set_ylabel("diff_me_keV [keV]")
        self.ax_right.grid(True, linestyle=":", alpha=0.6)
        self.canvas_right.draw()

    def _check_db_status(self):
        if self.db is not None:
            self.status_bar.showMessage(f"已加载数据库: {os.path.abspath(self.db_path)}")
        else:
            self.status_bar.showMessage("未找到默认 ionic_data.db，请点击“选择数据库”加载。")

    def select_db(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择离子数据库", "", "SQLite Database (*.db *.sqlite);;All Files (*)"
        )
        if path:
            self.db_path = path
            self.db = IonDatabase(path)
            self.btn_db.setToolTip(f"当前数据库: {path}")
            self.status_bar.showMessage(f"已切换数据库: {path}")

    def _on_mouse_move(self, event, side: str):
        if event.inaxes is not None and event.xdata is not None and event.ydata is not None:
            self.coord_label.setText(f"[{side}]  f = {event.xdata:.4f} Hz,  y = {event.ydata:.2f} keV")
        else:
            self.coord_label.setText("坐标: -")

    # ==================== CSV 导入与表格填充 ====================
    def import_csv(self):
        if self.db is None:
            QMessageBox.warning(self, "缺少数据库", "请先选择有效的 ionic_data.db 数据库文件。")
            return

        path, _ = QFileDialog.getOpenFileName(
            self, "导入离子数据表", "", "CSV Files (*.csv);;All Files (*)"
        )
        if not path:
            return

        try:
            self.status_bar.showMessage("正在读取 CSV 并查询数据库...")
            QApplication.processEvents()

            raw_df = pd.read_csv(path)
            raw_df.columns = [c.strip() for c in raw_df.columns]

            if "sigma_freq" in raw_df.columns and "sig_freq" not in raw_df.columns:
                raw_df["sig_freq"] = raw_df["sigma_freq"]
            elif "sig_freq" in raw_df.columns and "sigma_freq" not in raw_df.columns:
                raw_df["sigma_freq"] = raw_df["sig_freq"]

            required = {"ion_name", "freq", "sig_freq"}
            if not required.issubset(raw_df.columns):
                raise ValueError("CSV 必须包含列: ion_name, freq, sigma_freq (或 sig_freq)")

            db_info = self.db.query_ions(raw_df["ion_name"].astype(str).tolist(), allow_new=True)
            db_info = db_info.drop(columns=["ion_name"]).reset_index(drop=True)
            self.base_df = pd.concat([raw_df.reset_index(drop=True), db_info], axis=1)
            self._reset_cache()

            self.edit_path.setText(path)
            self._populate_table()
            self._init_empty_plots()
            self.status_bar.showMessage(f"成功导入 {len(self.base_df)} 个离子，请勾选 ref 与 fit 后点击拟合。")

        except Exception as e:
            QMessageBox.critical(self, "导入失败", str(e))
            self.status_bar.showMessage(f"导入失败: {e}")

    def _make_readonly_item(self, text: str, align=Qt.AlignCenter) -> QTableWidgetItem:
        item = QTableWidgetItem(text)
        item.setTextAlignment(align)
        item.setFlags(item.flags() & ~Qt.ItemIsEditable)
        return item

    def _make_checkbox_item(self, checked: bool = False, enabled: bool = True) -> QTableWidgetItem:
        item = QTableWidgetItem()
        flags = Qt.ItemIsSelectable | Qt.ItemIsUserCheckable
        if enabled:
            flags |= Qt.ItemIsEnabled
        item.setFlags(flags)
        item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
        return item

    def _populate_table(self):
        self._updating_table = True
        self.table.setRowCount(len(self.base_df))

        for row_idx, row in self.base_df.iterrows():
            is_new = (row["source"] == "new")

            sig_mq_str = f"{row['sig_m_over_q_lit']:.3e}" if pd.notna(row["sig_m_over_q_lit"]) else ""
            me_lit_str = f"{row['me_lit_kev']:.2f}" if pd.notna(row["me_lit_kev"]) else ""
            sig_me_lit_str = f"{row['sig_me_lit_kev']:.2f}" if pd.notna(row["sig_me_lit_kev"]) else ""

            self.table.setItem(row_idx, self.COL_IDX["ion_name"], self._make_readonly_item(str(row["std_ion_name"])))
            self.table.setItem(row_idx, self.COL_IDX["freq"], self._make_readonly_item(f"{row['freq']:.4f}"))
            self.table.setItem(row_idx, self.COL_IDX["sigma_freq"], self._make_readonly_item(f"{row['sig_freq']:.6f}"))
            self.table.setItem(row_idx, self.COL_IDX["source"], self._make_readonly_item(str(row["source"])))
            self.table.setItem(row_idx, self.COL_IDX["sig_mq_lit (u/e)"], self._make_readonly_item(sig_mq_str))
            self.table.setItem(row_idx, self.COL_IDX["me_lit_keV"], self._make_readonly_item(me_lit_str))
            self.table.setItem(row_idx, self.COL_IDX["sigma_me_lit_keV"], self._make_readonly_item(sig_me_lit_str))

            self.table.setItem(row_idx, self.COL_IDX["ref"], self._make_checkbox_item(False, enabled=not is_new))
            self.table.setItem(row_idx, self.COL_IDX["fit"], self._make_checkbox_item(False, enabled=True))

            for col_name in self.RESULT_COLS:
                self.table.setItem(row_idx, self.COL_IDX[col_name], self._make_readonly_item(""))

            self._update_row_color(row_idx)

        self._updating_table = False

    def _on_table_item_changed(self, item: QTableWidgetItem):
        if self._updating_table:
            return

        row = item.row()
        col = item.column()
        col_ref = self.COL_IDX["ref"]
        col_fit = self.COL_IDX["fit"]

        if col not in (col_ref, col_fit):
            return

        self._updating_table = True
        ref_item = self.table.item(row, col_ref)
        fit_item = self.table.item(row, col_fit)

        if col == col_ref:
            if ref_item.checkState() == Qt.Checked:
                fit_item.setCheckState(Qt.Checked)
        elif col == col_fit:
            if fit_item.checkState() == Qt.Unchecked and ref_item.checkState() == Qt.Checked:
                ref_item.setCheckState(Qt.Unchecked)

        self._update_row_color(row)
        self._updating_table = False
        self._reset_cache()

    def _update_row_color(self, row: int):
        is_ref = self.table.item(row, self.COL_IDX["ref"]).checkState() == Qt.Checked
        is_fit = self.table.item(row, self.COL_IDX["fit"]).checkState() == Qt.Checked

        if is_ref:
            color = self.COLOR_REF
        elif is_fit:
            color = self.COLOR_FIT
        else:
            color = self.COLOR_NONE

        for c in range(self.table.columnCount()):
            cell = self.table.item(row, c)
            if cell is not None:
                cell.setBackground(color)

    def _get_selected_rows(self):
        ref_rows, fit_rows = [], []
        for r in range(self.table.rowCount()):
            if self.table.item(r, self.COL_IDX["ref"]).checkState() == Qt.Checked:
                ref_rows.append(r)
            if self.table.item(r, self.COL_IDX["fit"]).checkState() == Qt.Checked:
                fit_rows.append(r)
        return ref_rows, fit_rows

    # ==================== 核心拟合与绘图 ====================
    def _execute_method(self, method: str):
        if self.base_df is None:
            raise RuntimeError("请先导入 CSV 文件。")

        ref_rows, fit_rows = self._get_selected_rows()
        ref_df = self.base_df.iloc[ref_rows].copy()
        target_df = self.base_df.iloc[fit_rows].copy()

        est_sys = self.chk_sys.isChecked()
        pull_th = self.spin_pull.value()

        if method == self.METHOD_CHEB:
            deg = self.spin_deg.value()
            if len(ref_rows) < deg + 2:
                raise ValueError(
                    f"Chebyshev (deg={deg}) 至少需要 {deg + 2} 个参考离子（当前仅勾选 {len(ref_rows)} 个）。"
                )
            cal = IMSMassCalibrator(db=None)
            res = cal.fit(ref_df, deg=deg, estimate_sys_err=est_sys)
            pred_df = cal.predict(target_df, include_sys_err=est_sys, pull_threshold=pull_th)
            msg = (
                f"[Chebyshev deg={res.deg}] Chi2_raw/dof = {res.chi2_raw:.2f}/{res.dof} "
                f"({res.reduced_chi2_raw:.2f}) | sigma_sys = {res.sigma_sys_u:.3e} u/e"
            )
        else:
            if len(ref_rows) < 3:
                raise ValueError(
                    f"(Bρ, C) 拟合至少需要 3 个参考离子（当前仅勾选 {len(ref_rows)} 个）。"
                )
            cal = BrhoCMassCalibrator(db=None)
            res = cal.fit(ref_df, estimate_sys_err=est_sys)
            pred_df = cal.predict(target_df, include_sys_err=est_sys, pull_threshold=pull_th)
            msg = (
                f"[(Bρ, C)] Bρ = {res.brho:.6f}±{res.sig_brho:.2e} T·m | "
                f"C = {res.C:.5f}±{res.sig_C:.2e} m (corr={res.corr_brho_C:.5f}) | "
                f"Chi2_raw/dof = {res.chi2_raw:.2f}/{res.dof} ({res.reduced_chi2_raw:.2f}) | "
                f"sigma_sys = {res.sigma_sys_u:.3e} u/e"
            )

        pred_df = pred_df.set_index(target_df.index)
        self.calibrators[method] = cal
        self.pred_dfs[method] = pred_df
        self.ref_rows_cache[method] = ref_rows
        self.export_dfs[method] = self._build_export_df(ref_rows, fit_rows, pred_df)
        self.status_msgs[method] = msg

    def run_calibration(self):
        if self.base_df is None:
            QMessageBox.warning(self, "提示", "请先导入 CSV 文件。")
            return

        method = self._current_method_key()
        method_label = "Chebyshev" if method == self.METHOD_CHEB else "(Bρ, C)"

        try:
            self.status_bar.showMessage(f"正在执行 {method_label} 拟合与留一法验证，请稍候...")
            QApplication.processEvents()

            self._execute_method(method)
            self._fill_result_columns(self.pred_dfs[method])
            self._update_plots(method)
            self.status_bar.showMessage(self.status_msgs[method])

        except Exception as e:
            QMessageBox.critical(self, "拟合失败", str(e))
            self.status_bar.showMessage(f"拟合失败: {e}")

    def _fill_result_columns(self, pred_df: pd.DataFrame):
        self._updating_table = True
        for r in range(self.table.rowCount()):
            for col_name in self.RESULT_COLS:
                self.table.item(r, self.COL_IDX[col_name]).setText("")

        for r, prow in pred_df.iterrows():
            self.table.item(r, self.COL_IDX["me_fit_keV"]).setText(f"{prow['me_fit_kev']:.2f}")
            self.table.item(r, self.COL_IDX["sig_me_stat_keV"]).setText(f"{prow['sig_me_stat_kev']:.2f}")
            self.table.item(r, self.COL_IDX["sig_me_sys_keV"]).setText(f"{prow['sig_me_sys_kev']:.2f}")
            self.table.item(r, self.COL_IDX["sig_me_tot_keV"]).setText(f"{prow['sig_me_tot_kev']:.2f}")
            diff_str = f"{prow['diff_me_kev']:.2f}" if pd.notna(prow["diff_me_kev"]) else ""
            pull_str = f"{prow['pull']:.3f}" if pd.notna(prow["pull"]) else ""
            self.table.item(r, self.COL_IDX["diff_me_keV"]).setText(diff_str)
            self.table.item(r, self.COL_IDX["pull"]).setText(pull_str)
            self.table.item(r, self.COL_IDX["consist_lit_value"]).setText(str(bool(prow["consist_lit_value"])))
        self._updating_table = False

    def _update_plots(self, method: str):
        cal = self.calibrators[method]
        pred_df = self.pred_dfs[method]
        ref_rows = self.ref_rows_cache[method]
        method_label = "Chebyshev" if method == self.METHOD_CHEB else "(Bρ, C)"
        n_params = (cal.result.deg + 1) if method == self.METHOD_CHEB else 2
        sigma_sys_u = cal.result.sigma_sys_u if self.chk_sys.isChecked() else 0.0

        # 1. 左图：带留一法验证的参考核残差图（χ²_raw/dof，误差棒不含 σ_sys）
        self.ax_left.clear()
        cal.plot_residuals(ax=self.ax_left, show_loocv=True)
        self.fig_left.tight_layout()
        self.canvas_left.draw()

        # 2. 右图：最终输出结果图（误差棒仅画统计+传递误差，标题分两行展示 stat / tot 两种约化卡方）
        self.ax_right.clear()
        ax = self.ax_right
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, zorder=1)

        valid_df = pred_df[pred_df["pull"].notna()].copy()
        title_lines = [f"Final Calibration Results vs AME2020 [{method_label}]"]

        if not valid_df.empty:
            sorted_df = valid_df.sort_values("freq")
            f_arr = sorted_df["freq"].to_numpy(dtype=float)
            sig_lit = sorted_df["sig_me_lit_kev"].to_numpy(dtype=float)
            ax.fill_between(
                f_arr, -sig_lit, sig_lit,
                color="gray", alpha=0.28, label="AME2020 ±1σ", zorder=1
            )

            ref_set = set(ref_rows)
            ref_mask = valid_df.index.isin(ref_set)
            ref_part = valid_df[ref_mask]
            est_part = valid_df[~ref_mask]

            if not ref_part.empty:
                ax.errorbar(
                    ref_part["freq"], ref_part["diff_me_kev"], yerr=ref_part["sig_me_stat_kev"],
                    fmt="o", color="tab:blue", capsize=4, label="Reference ions (stat+prop)", zorder=3
                )
            if not est_part.empty:
                ax.errorbar(
                    est_part["freq"], est_part["diff_me_kev"], yerr=est_part["sig_me_stat_kev"],
                    fmt="s", color="tab:red", capsize=4, label="Predicted ions (stat+prop)", zorder=4
                )

            for idx, row in valid_df.iterrows():
                color = "tab:blue" if idx in ref_set else "tab:red"
                ax.annotate(
                    row["ion_name"],
                    (row["freq"], row["diff_me_kev"]),
                    textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8, color=color, fontweight="bold"
                )

            # 右图左上角文本框标注系统误差
            if sigma_sys_u > 0:
                sys_vals = valid_df["sig_me_sys_kev"].to_numpy(dtype=float)
                vmin, vmax = float(np.min(sys_vals)), float(np.max(sys_vals))
                sys_kev_str = f"~{0.5 * (vmin + vmax):.1f} keV" if (vmax - vmin < 0.1) else f"{vmin:.1f}–{vmax:.1f} keV"
                info_txt = f"σ_sys = {sigma_sys_u:.3e} u/e ({sys_kev_str})\n(not included in error bars)"
            else:
                info_txt = "σ_sys = 0"
            ax.text(
                0.02, 0.96, info_txt, transform=ax.transAxes,
                va="top", ha="left", fontsize=8.5,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="gray", alpha=0.85),
            )

            # 计算 All fit 的 stat 与 tot 两种约化卡方
            n_all = len(valid_df)
            chi2_all_stat = float(np.sum(valid_df["pull_stat"] ** 2))
            chi2_all_tot = float(np.sum(valid_df["pull"] ** 2))
            dof_all = n_all - n_params

            if sigma_sys_u > 0:
                if dof_all > 0:
                    title_lines.append(
                        f"All fit (dof={dof_all}): "
                        f"χ²_ν(stat) = {chi2_all_stat / dof_all:.2f} ({chi2_all_stat:.2f}/{dof_all}) | "
                        f"χ²_ν(tot) = {chi2_all_tot / dof_all:.2f} ({chi2_all_tot:.2f}/{dof_all})"
                    )
                else:
                    title_lines.append(
                        f"All fit (N={n_all}): χ²(stat) = {chi2_all_stat:.2f} | χ²(tot) = {chi2_all_tot:.2f}"
                    )
            else:
                if dof_all > 0:
                    title_lines.append(
                        f"All fit (dof={dof_all}): χ²_ν = {chi2_all_tot / dof_all:.2f} ({chi2_all_tot:.2f}/{dof_all})"
                    )
                else:
                    title_lines.append(f"All fit (N={n_all}): χ² = {chi2_all_tot:.2f}")

            # 换行给出 Pred only 的 stat 与 tot 两种约化卡方
            if not est_part.empty:
                n_est = len(est_part)
                chi2_est_stat = float(np.sum(est_part["pull_stat"] ** 2))
                chi2_est_tot = float(np.sum(est_part["pull"] ** 2))
                if sigma_sys_u > 0:
                    title_lines.append(
                        f"Pred only (N={n_est}): "
                        f"χ²_ν(stat) = {chi2_est_stat / n_est:.2f} ({chi2_est_stat:.2f}/{n_est}) | "
                        f"χ²_ν(tot) = {chi2_est_tot / n_est:.2f} ({chi2_est_tot:.2f}/{n_est})"
                    )
                else:
                    title_lines.append(
                        f"Pred only (N={n_est}): χ²_ν = {chi2_est_tot / n_est:.2f} ({chi2_est_tot:.2f}/{n_est})"
                    )

        ax.set_xlabel("Revolution Frequency f [Hz]")
        ax.set_ylabel("diff_me_keV (Fit - Lit) [keV]")
        ax.set_title("\n".join(title_lines), fontsize=9.5)
        ax.legend(loc="best")
        ax.grid(True, linestyle=":", alpha=0.6)
        self.fig_right.tight_layout()
        self.canvas_right.draw()

    def _build_export_df(self, ref_rows: list, fit_rows: list, pred_df: pd.DataFrame) -> pd.DataFrame:
        ref_set = set(ref_rows)
        fit_set = set(fit_rows)
        out = pd.DataFrame({
            "ion_name": self.base_df["std_ion_name"],
            "freq": self.base_df["freq"],
            "sigma_freq": self.base_df["sig_freq"],
            "source": self.base_df["source"],
            "sig_mq_lit_u": self.base_df["sig_m_over_q_lit"],
            "me_lit_keV": self.base_df["me_lit_kev"],
            "sigma_me_lit_keV": self.base_df["sig_me_lit_kev"],
            "ref": [i in ref_set for i in range(len(self.base_df))],
            "fit": [i in fit_set for i in range(len(self.base_df))],
            "me_fit_keV": np.nan,
            "sig_me_stat_keV": np.nan,
            "sig_me_sys_keV": np.nan,
            "sig_me_tot_keV": np.nan,
            "diff_me_keV": np.nan,
            "pull_stat": np.nan,
            "pull": np.nan,
            "consist_lit_value": pd.NA,
        })
        for r, prow in pred_df.iterrows():
            out.loc[r, "me_fit_keV"] = prow["me_fit_kev"]
            out.loc[r, "sig_me_stat_keV"] = prow["sig_me_stat_kev"]
            out.loc[r, "sig_me_sys_keV"] = prow["sig_me_sys_kev"]
            out.loc[r, "sig_me_tot_keV"] = prow["sig_me_tot_kev"]
            out.loc[r, "diff_me_keV"] = prow["diff_me_kev"]
            out.loc[r, "pull_stat"] = prow["pull_stat"]
            out.loc[r, "pull"] = prow["pull"]
            out.loc[r, "consist_lit_value"] = bool(prow["consist_lit_value"])
        return out

    # ==================== 弹窗选择保存结果 ====================
    def save_csv(self):
        if self.base_df is None:
            QMessageBox.warning(self, "提示", "尚未导入数据。")
            return

        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("选择保存方式")
        msg_box.setText("请选择要保存的质量刻度结果：")
        msg_box.setInformativeText("若所选方法尚未计算，将按当前勾选的 ref/fit 自动计算后保存。")

        btn_cheb = msg_box.addButton("仅保存 Chebyshev", QMessageBox.AcceptRole)
        btn_brhoc = msg_box.addButton("仅保存 (Bρ, C)", QMessageBox.AcceptRole)
        btn_both = msg_box.addButton("两种都保存", QMessageBox.AcceptRole)
        btn_cancel = msg_box.addButton("取消", QMessageBox.RejectRole)

        msg_box.exec_()
        clicked = msg_box.clickedButton()
        if clicked == btn_cancel or clicked is None:
            return

        if clicked == btn_cheb:
            methods_to_save = [self.METHOD_CHEB]
            default_name = "final_masses_cheb.csv"
        elif clicked == btn_brhoc:
            methods_to_save = [self.METHOD_BRHOC]
            default_name = "final_masses_brhoC.csv"
        else:
            methods_to_save = [self.METHOD_CHEB, self.METHOD_BRHOC]
            default_name = "final_masses.csv"

        try:
            for m in methods_to_save:
                if self.export_dfs[m] is None:
                    self._execute_method(m)
        except Exception as e:
            QMessageBox.critical(self, "自动补算失败", str(e))
            self.status_bar.showMessage(f"保存前自动计算失败: {e}")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "保存结果表格", default_name, "CSV Files (*.csv);;All Files (*)"
        )
        if not path:
            return

        try:
            if len(methods_to_save) == 1:
                m = methods_to_save[0]
                self.export_dfs[m].to_csv(path, index=False)
                self.status_bar.showMessage(f"结果已保存至: {path}")
            else:
                base, ext = os.path.splitext(path)
                ext = ext if ext else ".csv"
                path_cheb = f"{base}_cheb{ext}"
                path_brhoc = f"{base}_brhoC{ext}"
                self.export_dfs[self.METHOD_CHEB].to_csv(path_cheb, index=False)
                self.export_dfs[self.METHOD_BRHOC].to_csv(path_brhoc, index=False)
                self.status_bar.showMessage(f"已同时保存: {path_cheb} 与 {path_brhoc}")
        except Exception as e:
            QMessageBox.critical(self, "保存失败", str(e))
            self.status_bar.showMessage(f"保存失败: {e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = IMSCalibrationGUI(db_path="ionic_data.db")
    window.show()
    sys.exit(app.exec_())
