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
    QTableWidget, QTableWidgetItem, QFileDialog, QMessageBox, QHeaderView,
    QSplitter
)

import matplotlib
matplotlib.use("Qt5Agg")
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

from ims_calibrator import IonDatabase, IMSMassCalibrator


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
        "sig_me_fit_keV",
        "diff_me_keV",
        "pull",
        "consist_lit_value",
    ]
    COL_IDX = {name: i for i, name in enumerate(COLUMNS)}

    COLOR_REF = QColor(215, 232, 255)   # 浅蓝：参考离子
    COLOR_FIT = QColor(255, 224, 224)   # 浅红：待测/估计离子
    COLOR_NONE = QColor(255, 255, 255)  # 白色：未选中

    def __init__(self, db_path: str = "ionic_data.db"):
        super().__init__()
        self.setWindowTitle("IMS Mass Calibration Tool (PyQt5)")
        self.resize(1450, 900)

        self.db_path = db_path
        self.db = IonDatabase(self.db_path) if os.path.exists(self.db_path) else None
        self.calibrator = None
        self.base_df = None      # 导入并查询数据库后的基础表
        self.result_df = None    # 拟合预测后的完整结果表
        self._updating_table = False

        self._init_ui()
        self._check_db_status()

    def _init_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)

        # 使用 QSplitter 方便用户上下拖动调整图表与表格高度比例
        splitter = QSplitter(Qt.Vertical)
        main_layout.addWidget(splitter)

        # ==================== 上半部分：左右两张图 ====================
        plot_widget = QWidget()
        plot_layout = QHBoxLayout(plot_widget)
        plot_layout.setContentsMargins(0, 0, 0, 0)

        # 左图：参考离子残差 + LOOCV
        left_box = QVBoxLayout()
        self.fig_left = Figure(figsize=(6.5, 4.2), dpi=100)
        self.ax_left = self.fig_left.add_subplot(111)
        self.canvas_left = FigureCanvas(self.fig_left)
        self.toolbar_left = NavigationToolbar(self.canvas_left, self)
        left_box.addWidget(self.toolbar_left)
        left_box.addWidget(self.canvas_left)

        # 右图：最终预测偏差图 (diff_me_keV vs freq + AME 灰色阴影)
        right_box = QVBoxLayout()
        self.fig_right = Figure(figsize=(6.5, 4.2), dpi=100)
        self.ax_right = self.fig_right.add_subplot(111)
        self.canvas_right = FigureCanvas(self.fig_right)
        self.toolbar_right = NavigationToolbar(self.canvas_right, self)
        right_box.addWidget(self.toolbar_right)
        right_box.addWidget(self.canvas_right)

        plot_layout.addLayout(left_box, 1)
        plot_layout.addLayout(right_box, 1)
        splitter.addWidget(plot_widget)

        # 绑定鼠标移动事件，用于右下角显示坐标
        self.canvas_left.mpl_connect("motion_notify_event", lambda e: self._on_mouse_move(e, "Left"))
        self.canvas_right.mpl_connect("motion_notify_event", lambda e: self._on_mouse_move(e, "Right"))

        # ==================== 下半部分：控制栏 + 表格 ====================
        bottom_widget = QWidget()
        bottom_layout = QVBoxLayout(bottom_widget)
        bottom_layout.setContentsMargins(0, 4, 0, 0)

        # 控制栏（同一行）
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

        ctrl_layout.addWidget(QLabel("阶数 deg:"))
        self.spin_deg = QSpinBox()
        self.spin_deg.setRange(1, 6)
        self.spin_deg.setValue(3)
        ctrl_layout.addWidget(self.spin_deg)

        ctrl_layout.addWidget(QLabel("Pull阈值:"))
        self.spin_pull = QDoubleSpinBox()
        self.spin_pull.setRange(0.5, 10.0)
        self.spin_pull.setSingleStep(0.5)
        self.spin_pull.setValue(2.0)
        ctrl_layout.addWidget(self.spin_pull)

        self.chk_sys = QCheckBox("评估系统误差")
        self.chk_sys.setChecked(True)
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
        splitter.setSizes([450, 400])

        # ==================== 底部状态栏 ====================
        self.status_bar = self.statusBar()
        self.coord_label = QLabel("坐标: -")
        self.coord_label.setMinimumWidth(260)
        self.coord_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.status_bar.addPermanentWidget(self.coord_label)

        self._init_empty_plots()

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

            # 兼容 sig_freq 与 sigma_freq
            if "sigma_freq" in raw_df.columns and "sig_freq" not in raw_df.columns:
                raw_df["sig_freq"] = raw_df["sigma_freq"]
            elif "sig_freq" in raw_df.columns and "sigma_freq" not in raw_df.columns:
                raw_df["sigma_freq"] = raw_df["sig_freq"]

            required = {"ion_name", "freq", "sig_freq"}
            if not required.issubset(raw_df.columns):
                raise ValueError(f"CSV 必须包含列: ion_name, freq, sigma_freq (或 sig_freq)")

            db_info = self.db.query_ions(raw_df["ion_name"].astype(str).tolist(), allow_new=True)
            # 按行合并（避免重复 ion_name 导致笛卡尔积）
            db_info = db_info.drop(columns=["ion_name"]).reset_index(drop=True)
            self.base_df = pd.concat([raw_df.reset_index(drop=True), db_info], axis=1)
            self.result_df = None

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

            # ref / fit 复选框（新核素不允许作为 ref）
            self.table.setItem(row_idx, self.COL_IDX["ref"], self._make_checkbox_item(False, enabled=not is_new))
            self.table.setItem(row_idx, self.COL_IDX["fit"], self._make_checkbox_item(False, enabled=True))

            # 结果列初始置空
            for col_name in ["me_fit_keV", "sig_me_fit_keV", "diff_me_keV", "pull", "consist_lit_value"]:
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
                # 勾选 ref 时自动勾选 fit
                fit_item.setCheckState(Qt.Checked)
        elif col == col_fit:
            if fit_item.checkState() == Qt.Unchecked and ref_item.checkState() == Qt.Checked:
                # 取消 fit 时同步取消 ref
                ref_item.setCheckState(Qt.Unchecked)

        self._update_row_color(row)
        self._updating_table = False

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

    # ==================== 核心拟合与绘图 ====================
    def run_calibration(self):
        if self.base_df is None:
            QMessageBox.warning(self, "提示", "请先导入 CSV 文件。")
            return

        ref_rows = []
        fit_rows = []
        for r in range(self.table.rowCount()):
            is_ref = self.table.item(r, self.COL_IDX["ref"]).checkState() == Qt.Checked
            is_fit = self.table.item(r, self.COL_IDX["fit"]).checkState() == Qt.Checked
            if is_ref:
                ref_rows.append(r)
            if is_fit:
                fit_rows.append(r)

        deg = self.spin_deg.value()
        if len(ref_rows) < deg + 2:
            QMessageBox.warning(
                self, "参考离子不足",
                f"当前阶数 deg={deg} 至少需要 {deg + 2} 个参考离子（当前仅勾选了 {len(ref_rows)} 个）。"
            )
            return

        try:
            self.status_bar.showMessage("正在执行切比雪夫多项式拟合与留一法验证，请稍候...")
            QApplication.processEvents()

            ref_df = self.base_df.iloc[ref_rows].copy()
            target_df = self.base_df.iloc[fit_rows].copy()

            self.calibrator = IMSMassCalibrator(db=None)
            res = self.calibrator.fit(
                ref_df,
                deg=deg,
                estimate_sys_err=self.chk_sys.isChecked()
            )
            pred_df = self.calibrator.predict(
                target_df,
                include_sys_err=self.chk_sys.isChecked(),
                pull_threshold=self.spin_pull.value()
            )

            # 更新表格中的结果列
            self._updating_table = True
            # 先清空所有结果列
            for r in range(self.table.rowCount()):
                for col_name in ["me_fit_keV", "sig_me_fit_keV", "diff_me_keV", "pull", "consist_lit_value"]:
                    self.table.item(r, self.COL_IDX[col_name]).setText("")

            # 写入已勾选 fit 的行
            pred_df = pred_df.set_index(target_df.index)
            for r, prow in pred_df.iterrows():
                self.table.item(r, self.COL_IDX["me_fit_keV"]).setText(f"{prow['me_fit_kev']:.2f}")
                self.table.item(r, self.COL_IDX["sig_me_fit_keV"]).setText(f"{prow['sig_me_fit_kev']:.2f}")
                diff_str = f"{prow['diff_me_kev']:.2f}" if pd.notna(prow["diff_me_kev"]) else ""
                pull_str = f"{prow['pull']:.3f}" if pd.notna(prow["pull"]) else ""
                self.table.item(r, self.COL_IDX["diff_me_keV"]).setText(diff_str)
                self.table.item(r, self.COL_IDX["pull"]).setText(pull_str)
                self.table.item(r, self.COL_IDX["consist_lit_value"]).setText(str(bool(prow["consist_lit_value"])))
            self._updating_table = False

            # 记录用于导出的完整结果表
            self.result_df = self._build_export_df(ref_rows, fit_rows, pred_df)

            # 刷新左右两张图
            self._update_plots(ref_rows, pred_df)

            self.status_bar.showMessage(
                f"拟合完成 | deg={res.deg} | Chi2/dof = {res.chi2:.3f}/{res.dof} "
                f"(Reduced Chi2 = {res.reduced_chi2:.3f}) | sigma_sys = {res.sigma_sys_u:.3e} u/e"
            )

        except Exception as e:
            QMessageBox.critical(self, "拟合失败", str(e))
            self.status_bar.showMessage(f"拟合失败: {e}")

    def _update_plots(self, ref_rows: list, pred_df: pd.DataFrame):
        # 1. 左图：带留一法验证的参考核残差图
        self.ax_left.clear()
        self.calibrator.plot_residuals(ax=self.ax_left, show_loocv=True)
        self.canvas_left.draw()

        # 2. 右图：最终输出结果图 (y=0, y=diff_me_keV, 灰色阴影=±sig_me_lit_keV)
        self.ax_right.clear()
        ax = self.ax_right
        ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, zorder=1)

        # 仅绘制存在文献值的离子 (diff_me_kev 有效)
        valid_df = pred_df[pred_df["diff_me_kev"].notna()].copy()
        if not valid_df.empty:
            # 灰色阴影表示 AME2020 文献误差 ±sig_me_lit_keV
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
                    ref_part["freq"], ref_part["diff_me_kev"], yerr=ref_part["sig_me_fit_kev"],
                    fmt="o", color="tab:blue", capsize=4, label="Reference ions", zorder=3
                )
            if not est_part.empty:
                ax.errorbar(
                    est_part["freq"], est_part["diff_me_kev"], yerr=est_part["sig_me_fit_kev"],
                    fmt="s", color="tab:red", capsize=4, label="Predicted ions", zorder=4
                )

            # 标注离子名称（参考蓝色，估计红色）
            for idx, row in valid_df.iterrows():
                color = "tab:blue" if idx in ref_set else "tab:red"
                ax.annotate(
                    row["ion_name"],
                    (row["freq"], row["diff_me_kev"]),
                    textcoords="offset points", xytext=(0, 8),
                    ha="center", fontsize=8, color=color, fontweight="bold"
                )

        ax.set_xlabel("Revolution Frequency f [Hz]")
        ax.set_ylabel("diff_me_keV (Fit - Lit) [keV]")
        ax.set_title("Final Calibration Results vs AME2020")
        ax.legend()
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
            "sig_me_fit_keV": np.nan,
            "diff_me_keV": np.nan,
            "pull": np.nan,
            "consist_lit_value": pd.NA,
        })
        for r, prow in pred_df.iterrows():
            out.loc[r, "me_fit_keV"] = prow["me_fit_kev"]
            out.loc[r, "sig_me_fit_keV"] = prow["sig_me_fit_kev"]
            out.loc[r, "diff_me_keV"] = prow["diff_me_kev"]
            out.loc[r, "pull"] = prow["pull"]
            out.loc[r, "consist_lit_value"] = bool(prow["consist_lit_value"])
        return out

    def save_csv(self):
        if self.result_df is None:
            QMessageBox.warning(self, "提示", "尚未生成拟合结果，请先点击“拟合”。")
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "保存结果表格", "final_masses.csv", "CSV Files (*.csv);;All Files (*)"
        )
        if not path:
            return

        try:
            self.result_df.to_csv(path, index=False)
            self.status_bar.showMessage(f"结果已保存至: {path}")
        except Exception as e:
            QMessageBox.critical(self, "保存失败", str(e))
            self.status_bar.showMessage(f"保存失败: {e}")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = IMSCalibrationGUI(db_path="ionic_data.db")
    window.show()
    sys.exit(app.exec_())
