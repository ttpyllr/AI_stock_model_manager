# -*- coding: utf-8 -*-
"""股票模型管理工具 —— Streamlit 版

由原终端菜单版改造而来，功能完全一致：
  1. 预测下一交易日
  2. 从头训练模型（可选启用安全停止 EarlyStopping：patience / min_delta）
  3. 使用最新数据增量更新模型
  4. 删除指定股票的模型
  5. 删除全部模型
  6. 查看已保存的模型文件（侧边栏表格实时展示）

运行方式：
    streamlit run 股票模型管理工具_Streamlit应用.py

依赖安装：
    pip install streamlit yfinance pandas tensorflow scikit-learn joblib
"""

import glob
import io
import os
import sys
import contextlib
import traceback

import joblib
import pandas as pd
import streamlit as st
import yfinance as yf

from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.models import Sequential, load_model
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# =========================
# 基础配置
# =========================

DEFAULT_DESKTOP_DIR = os.path.join(os.path.expanduser("~"), "Desktop")
DEFAULT_MODEL_DIR = os.path.join(DEFAULT_DESKTOP_DIR, "stock_models")

FEATURE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

# 当前生效的模型目录（可在侧边栏修改），初始为桌面 stock_models
if "MODEL_DIR" not in st.session_state:
    st.session_state.MODEL_DIR = DEFAULT_MODEL_DIR


def ensure_model_directory(model_dir):
    """创建模型文件夹。"""
    os.makedirs(model_dir, exist_ok=True)


def get_paths(ticker, model_dir):
    """获取一只股票对应的模型文件路径。"""
    ticker = ticker.strip().upper()

    return {
        "model": os.path.join(model_dir, f"{ticker}_model.keras"),
        "scaler_x": os.path.join(model_dir, f"{ticker}_scaler_x.joblib"),
        "scaler_y": os.path.join(model_dir, f"{ticker}_scaler_y.joblib"),
    }


def get_model_files(model_dir):
    """获取所有模型相关文件。"""
    patterns = ["*_model.keras", "*_scaler_x.joblib", "*_scaler_y.joblib"]
    files = []

    for pattern in patterns:
        files.extend(glob.glob(os.path.join(model_dir, pattern)))

    return sorted(set(files))


def model_exists(ticker, model_dir):
    """检查一只股票的完整模型文件是否存在。"""
    paths = get_paths(ticker, model_dir)
    return all(os.path.exists(path) for path in paths.values())


# =========================
# 数据处理与模型构建
# =========================

def normalize_download(data):
    """统一处理 yfinance 返回的列名和数据格式。"""
    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)

    data = data[FEATURE_COLUMNS].dropna()
    return data


def download_data(ticker, start_date):
    """下载股票数据。"""
    data = yf.download(
        ticker,
        start=start_date,
        interval="1d",
        auto_adjust=True,
        progress=False,
    )

    if data.empty:
        raise ValueError(f"未找到股票代码：{ticker}，请检查代码是否正确。")

    data = normalize_download(data)

    if data.empty:
        raise ValueError(f"{ticker} 没有可用的有效数据。")

    return data


def build_training_data(data):
    """构造下一交易日收盘价预测数据。"""
    data = data.copy()
    data["Target"] = data["Close"].shift(-1)
    data = data.dropna()

    if data.empty:
        raise ValueError("有效训练数据不足。")

    X = data[FEATURE_COLUMNS]
    y = data["Target"]

    return X, y


def create_model():
    """创建原始结构的神经网络模型。"""
    model = Sequential([
        Dense(256, activation="relu", input_shape=(len(FEATURE_COLUMNS),)),
        Dropout(0.2),
        Dense(128, activation="relu"),
        Dropout(0.2),
        Dense(64, activation="relu"),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dropout(0.2),
        Dense(1),
    ])

    model.compile(optimizer="adam", loss="mse")
    return model


def save_training_artifacts(paths, model, scaler_x, scaler_y):
    """保存模型和两个标准化器。"""
    try:
        model.save(paths["model"])
        joblib.dump(scaler_x, paths["scaler_x"])
        joblib.dump(scaler_y, paths["scaler_y"])
        print(f"模型已保存至：{os.path.dirname(paths['model'])}")
    except PermissionError:
        raise PermissionError(
            "无法保存模型。请关闭占用文件的程序，"
            "删除旧模型后重试；必要时以管理员身份运行。"
        )


def load_training_artifacts(ticker, model_dir):
    """加载一只股票的模型和标准化器。"""
    if not model_exists(ticker, model_dir):
        raise FileNotFoundError(
            f"未找到 {ticker} 的完整模型文件，请先训练模型。"
        )

    paths = get_paths(ticker, model_dir)

    model = load_model(paths["model"])
    scaler_x = joblib.load(paths["scaler_x"])
    scaler_y = joblib.load(paths["scaler_y"])

    return model, scaler_x, scaler_y


# =========================
# 功能一：训练模型
# =========================

def train_model(
    ticker,
    model_dir,
    start_date="2020-01-01",
    epochs=1000,
    use_early_stopping=True,
    patience=200,
    min_delta=0.0,
):
    """从头训练并保存模型。

    use_early_stopping：是否启用安全停止（验证损失不再改善时自动停止）。
    patience：验证损失连续多少轮改善不足后自动停止。
    min_delta：验证损失至少下降多少，才视为一次有效改善。
    """
    ensure_model_directory(model_dir)
    ticker = ticker.strip().upper()
    paths = get_paths(ticker, model_dir)

    print(f"正在下载 {ticker} 历史数据...")
    data = download_data(ticker, start_date)

    if len(data) < 100:
        raise ValueError("历史数据太少，无法可靠训练模型。")

    print(
        f"数据范围：{data.index[0].date()} 至 "
        f"{data.index[-1].date()}，共 {len(data)} 条"
    )

    X, y = build_training_data(data)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        shuffle=False,
    )

    scaler_x = StandardScaler()
    X_train_scaled = scaler_x.fit_transform(X_train)
    X_test_scaled = scaler_x.transform(X_test)

    scaler_y = StandardScaler()
    y_train_scaled = scaler_y.fit_transform(
        y_train.values.reshape(-1, 1)
    ).ravel()

    model = create_model()

    # ---- 根据选项决定是否启用安全停止 ----
    callbacks = []

    if use_early_stopping:
        early_stopping = EarlyStopping(
            monitor="val_loss",
            patience=patience,
            min_delta=min_delta,
            restore_best_weights=True,
        )
        callbacks.append(early_stopping)

        print(
            f"已启用安全停止：验证损失连续 {patience} 轮改善不足 "
            f"{min_delta} 时自动停止，并恢复表现最好的权重。"
        )
    else:
        print("未启用安全停止，将训练至设定的最大轮数。")

    print("开始训练模型...")
    history = model.fit(
        X_train_scaled,
        y_train_scaled,
        epochs=epochs,
        batch_size=32,
        validation_split=0.1,
        verbose=1,
        callbacks=callbacks,
    )

    actual_epochs = len(history.history["loss"])
    print(f"训练结束，实际完成 {actual_epochs} 轮（设定上限 {epochs} 轮）。")

    predictions = scaler_y.inverse_transform(
        model.predict(X_test_scaled, verbose=0)
    )

    mae = mean_absolute_error(y_test, predictions)
    print(f"测试集平均绝对误差 MAE：{mae:.2f}")

    save_training_artifacts(paths, model, scaler_x, scaler_y)

    return mae


# =========================
# 功能二：预测下一交易日
# =========================

def predict_next_close(ticker, model_dir):
    """加载已有模型，预测下一交易日收盘价。

    返回结果字典；若无模型则先自动训练。
    """
    ticker = ticker.strip().upper()

    if not model_exists(ticker, model_dir):
        print(f"未找到 {ticker} 的模型，开始自动训练。")
        train_model(ticker, model_dir)

    model, scaler_x, scaler_y = load_training_artifacts(ticker, model_dir)

    print(f"正在获取 {ticker} 最新数据...")
    data = download_data(ticker, "2024-01-01")

    if len(data) < 5:
        raise ValueError("最新数据不足，无法进行预测。")

    latest_features = scaler_x.transform(
        data[FEATURE_COLUMNS].values[[-1]]
    )

    prediction_scaled = model.predict(latest_features, verbose=0)
    next_prediction = float(
        scaler_y.inverse_transform(prediction_scaled)[0][0]
    )

    latest_close = float(data["Close"].iloc[-1])
    latest_date = data.index[-1].date()

    change = next_prediction - latest_close
    change_pct = change / latest_close * 100

    result = {
        "ticker": ticker,
        "latest_date": str(latest_date),
        "latest_close": latest_close,
        "next_prediction": next_prediction,
        "change": change,
        "change_pct": change_pct,
    }

    print(
        f"{ticker} | 最新收盘 {latest_close:.2f} "
        f"-> 预测 {next_prediction:.2f} "
        f"({change:+.2f}, {change_pct:+.2f}%)"
    )

    return result


# =========================
# 功能三：增量更新模型
# =========================

def update_model(
    ticker,
    model_dir,
    new_data_start="2024-01-01",
    fine_tune_epochs=10,
):
    """加载旧模型，使用最新数据微调并覆盖保存。"""
    ticker = ticker.strip().upper()

    if not model_exists(ticker, model_dir):
        raise FileNotFoundError(
            f"未找到 {ticker} 的完整模型文件，请先训练模型。"
        )

    model, scaler_x, scaler_y = load_training_artifacts(ticker, model_dir)

    print(f"正在获取 {ticker} 从 {new_data_start} 至今的数据...")
    data = download_data(ticker, new_data_start)

    if len(data) < 10:
        raise ValueError("新数据不足，无法更新模型。")

    X_new, y_new = build_training_data(data)

    # 必须复用旧标准化器，不能重新 fit
    X_new_scaled = scaler_x.transform(X_new)
    y_new_scaled = scaler_y.transform(
        y_new.values.reshape(-1, 1)
    ).ravel()

    print(f"开始增量微调，共 {fine_tune_epochs} 轮...")
    model.fit(
        X_new_scaled,
        y_new_scaled,
        epochs=fine_tune_epochs,
        batch_size=16,
        verbose=1,
    )

    paths = get_paths(ticker, model_dir)
    save_training_artifacts(paths, model, scaler_x, scaler_y)

    print("模型更新完成。")


# =========================
# 功能四：删除模型
# =========================

def delete_one_model(ticker, model_dir):
    """删除指定股票的三个模型文件，返回被删除的文件名列表。"""
    ticker = ticker.strip().upper()
    paths = get_paths(ticker, model_dir)

    existing_files = [
        path for path in paths.values() if os.path.exists(path)
    ]

    if not existing_files:
        raise FileNotFoundError(f"未找到 {ticker} 的模型文件。")

    return delete_files(existing_files)


def delete_all_models(model_dir):
    """删除所有模型文件，返回被删除的文件名列表。"""
    files = get_model_files(model_dir)

    if not files:
        raise FileNotFoundError("当前没有可删除的模型文件。")

    return delete_files(files)


def delete_files(files):
    """批量删除文件，并统计结果。"""
    success = []
    fail = 0

    for file_path in files:
        try:
            os.remove(file_path)
            print(f"已删除：{os.path.basename(file_path)}")
            success.append(os.path.basename(file_path))
        except PermissionError:
            print(
                f"删除失败，文件被占用或权限不足："
                f"{os.path.basename(file_path)}"
            )
            fail += 1
        except Exception as error:
            print(
                f"删除失败：{os.path.basename(file_path)}，错误：{error}"
            )
            fail += 1

    print(f"清理完成：成功 {len(success)} 个，失败 {fail} 个。")
    return success


# =========================
# 日志实时捕获工具
# =========================

class _StreamlitWriter(io.TextIOBase):
    """把写入的文本按行累积，并实时刷新到 Streamlit 代码块。"""

    def __init__(self, placeholder, max_keep=6000):
        self.placeholder = placeholder
        self.buffer = ""
        self.max_keep = max_keep

    def write(self, text):
        if not text:
            return 0

        self.buffer += text

        if len(self.buffer) > self.max_keep:
            self.buffer = self.buffer[-self.max_keep:]

        # 仅在遇到换行时刷新，降低重绘频率
        if "\n" in text:
            self.placeholder.code(self.buffer[-self.max_keep:], language="text")

        return len(text)

    def flush(self):
        self.placeholder.code(self.buffer[-self.max_keep:], language="text")

    def isatty(self):
        return False


@contextlib.contextmanager
def capture_logs(placeholder):
    """把训练/print 输出实时重定向到指定的 Streamlit 容器。"""
    writer = _StreamlitWriter(placeholder)
    old_stdout, old_stderr = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = writer, writer
    try:
        yield writer
    finally:
        sys.stdout, sys.stderr = old_stdout, old_stderr
        writer.flush()


# =========================
# Streamlit 页面
# =========================

st.set_page_config(
    page_title="股票模型管理工具",
    layout="wide",
)

st.title("股票模型管理工具（Streamlit 版）")
st.caption(
    "模型预测仅反映历史数据的统计规律，高度不确定，不构成任何投资建议。"
)

# ---------- 侧边栏：模型目录设置 ----------
with st.sidebar:
    st.header("设置")

    model_dir_input = st.text_input(
        "模型保存目录",
        value=st.session_state.MODEL_DIR,
        help="模型 .keras 与标准化器 .joblib 文件的存放位置。",
    )

    if model_dir_input.strip():
        st.session_state.MODEL_DIR = model_dir_input.strip()

    active_dir = st.session_state.MODEL_DIR
    st.write(f"当前模型目录：`{active_dir}`")

    if st.button("打开/创建模型目录"):
        ensure_model_directory(active_dir)
        st.success("模型目录已就绪。")

    st.divider()
    st.subheader("已保存的模型文件")

    files = get_model_files(active_dir)

    if files:
        table_rows = []
        for fp in files:
            try:
                stat = os.stat(fp)
                size_kb = stat.st_size / 1024
                mtime = pd.to_datetime(stat.st_mtime, unit="s").strftime(
                    "%Y-%m-%d %H:%M"
                )
            except Exception:
                size_kb = float("nan")
                mtime = "-"

            table_rows.append(
                {
                    "文件名": os.path.basename(fp),
                    "大小(KB)": round(size_kb, 1),
                    "修改时间": mtime,
                }
            )

        st.dataframe(
            pd.DataFrame(table_rows),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("当前没有已保存的模型文件。")

MODEL_DIR = st.session_state.MODEL_DIR
ensure_model_directory(MODEL_DIR)

# ---------- 主区域：功能标签页 ----------
tab_predict, tab_train, tab_update, tab_delete = st.tabs(
    ["预测下一交易日", "训练模型", "增量更新", "删除模型"]
)


# ===== 标签一：预测 =====
with tab_predict:
    st.subheader("预测下一交易日收盘价")

    with st.form("predict_form"):
        p_ticker = st.text_input(
            "股票代码", placeholder="例如：AAPL、VOO、0700.HK"
        )
        p_submit = st.form_submit_button("开始预测", type="primary")

    p_log = st.empty()

    if p_submit:
        if not p_ticker.strip():
            st.warning("请输入股票代码。")
        else:
            with capture_logs(p_log):
                try:
                    with st.spinner("预测中（若无模型会自动先训练）..."):
                        result = predict_next_close(p_ticker, MODEL_DIR)

                    st.session_state["last_prediction"] = result
                except Exception as error:
                    print(traceback.format_exc())
                    st.session_state.pop("last_prediction", None)
                    st.error(f"预测失败：{error}")

    if "last_prediction" in st.session_state:
        r = st.session_state["last_prediction"]
        st.markdown("### 预测结果")
        c1, c2, c3 = st.columns(3)
        c1.metric("最新交易日", r["latest_date"])
        c2.metric("最新收盘价", f'{r["latest_close"]:.2f}')
        c3.metric(
            "下一交易日预测",
            f'{r["next_prediction"]:.2f}',
            f'{r["change"]:+.2f} ({r["change_pct"]:+.2f}%)',
        )


# ===== 标签二：训练 =====
with tab_train:
    st.subheader("从头训练模型")

    with st.form("train_form"):
        t_ticker = st.text_input("股票代码", placeholder="例如：AAPL、VOO")

        col_a, col_b = st.columns(2)
        with col_a:
            t_start = st.text_input("训练开始日期", value="2020-01-01")
            t_epochs = st.number_input(
                "最大训练轮数", min_value=10, max_value=5000, value=1000
            )
        with col_b:
            t_use_es = st.checkbox(
                "启用安全停止（验证损失不再改善时自动停止）",
                value=True,
            )
            t_patience = st.number_input(
                "等待轮数 patience", min_value=1, max_value=2000, value=200
            )
            t_min_delta = st.number_input(
                "最小改善幅度 min_delta",
                min_value=0.0,
                max_value=100.0,
                value=0.0,
                step=0.0001,
                format="%.4f",
            )

        t_submit = st.form_submit_button("开始训练", type="primary")

    t_log = st.empty()

    if t_submit:
        if not t_ticker.strip():
            st.warning("请输入股票代码。")
        else:
            with capture_logs(t_log):
                try:
                    with st.spinner("训练进行中，请勿关闭页面..."):
                        mae = train_model(
                            t_ticker,
                            MODEL_DIR,
                            start_date=t_start.strip() or "2020-01-01",
                            epochs=int(t_epochs),
                            use_early_stopping=bool(t_use_es),
                            patience=int(t_patience),
                            min_delta=float(t_min_delta),
                        )
                    st.success(f"训练完成，测试集 MAE：{mae:.2f}，模型已保存。")
                except Exception as error:
                    print(traceback.format_exc())
                    st.error(f"训练失败：{error}")

    st.divider()
    st.caption(
        "patience 越小越早停（50~100 更激进，200 更宽松）；"
        "min_delta 设为正值（如 0.0001）要求损失明显下降才算改善，可防噪声反复。"
    )


# ===== 标签三：增量更新 =====
with tab_update:
    st.subheader("使用最新数据增量更新模型")
    st.caption("加载旧模型，仅对最新数据微调后覆盖保存，复用旧标准化器。")

    with st.form("update_form"):
        u_ticker = st.text_input("股票代码", placeholder="例如：AAPL、VOO")

        col_a, col_b = st.columns(2)
        with col_a:
            u_start = st.text_input("新数据开始日期", value="2024-01-01")
        with col_b:
            u_epochs = st.number_input(
                "微调轮数", min_value=1, max_value=500, value=10
            )

        u_submit = st.form_submit_button("开始更新", type="primary")

    u_log = st.empty()

    if u_submit:
        if not u_ticker.strip():
            st.warning("请输入股票代码。")
        else:
            with capture_logs(u_log):
                try:
                    with st.spinner("更新中..."):
                        update_model(
                            u_ticker,
                            MODEL_DIR,
                            new_data_start=u_start.strip() or "2024-01-01",
                            fine_tune_epochs=int(u_epochs),
                        )
                    st.success("模型更新完成。")
                except Exception as error:
                    print(traceback.format_exc())
                    st.error(f"更新失败：{error}")


# ===== 标签四：删除 =====
with tab_delete:
    st.subheader("删除模型文件")

    with st.form("delete_one_form"):
        d_ticker = st.text_input("要删除模型的股票代码")
        d_one_submit = st.form_submit_button("删除指定模型")

    if d_one_submit:
        if not d_ticker.strip():
            st.warning("请输入股票代码。")
        else:
            try:
                deleted = delete_one_model(d_ticker, MODEL_DIR)
                st.success(f"已删除 {len(deleted)} 个文件：{', '.join(deleted)}")
                st.rerun()
            except Exception as error:
                st.error(f"删除失败：{error}")

    st.divider()

    with st.form("delete_all_form"):
        st.markdown("**危险操作：删除全部模型文件**")
        d_all_confirm = st.checkbox("我确认要删除所有模型文件")
        d_all_submit = st.form_submit_button("删除全部模型")

    if d_all_submit:
        if not d_all_confirm:
            st.warning("请先勾选确认后再删除全部模型。")
        else:
            try:
                deleted = delete_all_models(MODEL_DIR)
                st.success(f"已删除 {len(deleted)} 个文件。")
                st.rerun()
            except Exception as error:
                st.error(f"删除失败：{error}")