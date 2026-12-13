import glob
import os
import joblib
import yfinance as yf
import pandas as pd
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.models import Sequential, load_model
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# =========================
# 基础配置
# =========================

DESKTOP_DIR = os.path.join(os.path.expanduser("~"), "Desktop")
MODEL_DIR = os.path.join(DESKTOP_DIR, "stock_models")

FEATURE_COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


def ensure_model_directory():
    """创建桌面模型文件夹。"""
    os.makedirs(MODEL_DIR, exist_ok=True)


def get_paths(ticker):
    """获取一只股票对应的模型文件路径。"""
    ticker = ticker.strip().upper()

    return {
        "model": os.path.join(MODEL_DIR, f"{ticker}_model.keras"),
        "scaler_x": os.path.join(MODEL_DIR, f"{ticker}_scaler_x.joblib"),
        "scaler_y": os.path.join(MODEL_DIR, f"{ticker}_scaler_y.joblib")
    }


def get_model_files():
    """获取所有模型相关文件。"""
    patterns = ["*_model.keras", "*_scaler_x.joblib", "*_scaler_y.joblib"]
    files = []

    for pattern in patterns:
        files.extend(glob.glob(os.path.join(MODEL_DIR, pattern)))

    return sorted(set(files))


def model_exists(ticker):
    """检查一只股票的完整模型文件是否存在。"""
    paths = get_paths(ticker)
    return all(os.path.exists(path) for path in paths.values())


def ask_yes_no(question):
    """询问用户是否确认。"""
    answer = input(f"{question}（输入 y 确认，其他键取消）：")
    return answer.strip().lower() == "y"


def ask_yes_no_default_yes(question):
    """询问是否，直接回车默认为“是”。"""
    answer = input(f"{question}（输入 y/n，直接回车默认 y）：").strip().lower()
    return answer != "n"


def ask_float(question, default_value):
    """询问浮点数，直接回车时使用默认值。"""
    answer = input(f"{question}（直接回车使用 {default_value}）：").strip()

    if not answer:
        return default_value

    try:
        return float(answer)
    except ValueError:
        print("输入无效，将使用默认值。")
        return default_value


def ask_int(question, default_value):
    """询问整数，直接回车时使用默认值。"""
    answer = input(f"{question}（直接回车使用 {default_value}）：").strip()

    if not answer:
        return default_value

    try:
        return int(answer)
    except ValueError:
        print("输入无效，将使用默认值。")
        return default_value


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
        progress=False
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
        Dense(1)
    ])

    model.compile(optimizer="adam", loss="mse")
    return model


def save_training_artifacts(paths, model, scaler_x, scaler_y):
    """保存模型和两个标准化器。"""
    try:
        model.save(paths["model"])
        joblib.dump(scaler_x, paths["scaler_x"])
        joblib.dump(scaler_y, paths["scaler_y"])
        print(f"模型已保存至：{MODEL_DIR}")
    except PermissionError:
        raise PermissionError(
            "无法保存模型。请关闭占用文件的程序，"
            "删除旧模型后重试；必要时以管理员身份运行。"
        )


def load_training_artifacts(ticker):
    """加载一只股票的模型和标准化器。"""
    if not model_exists(ticker):
        raise FileNotFoundError(
            f"未找到 {ticker} 的完整模型文件，请先训练模型。"
        )

    paths = get_paths(ticker)

    model = load_model(paths["model"])
    scaler_x = joblib.load(paths["scaler_x"])
    scaler_y = joblib.load(paths["scaler_y"])

    return model, scaler_x, scaler_y


# =========================
# 功能一：训练模型
# =========================

def train_model(
    ticker,
    start_date="2020-01-01",
    epochs=1000,
    use_early_stopping=True,
    patience=200,
    min_delta=0.0
):
    """从头训练并保存模型。

    use_early_stopping：是否启用安全停止（验证损失不再改善时自动停止）。
    patience：验证损失连续多少轮改善不足后自动停止。
    min_delta：验证损失至少下降多少，才视为一次有效改善。
    """
    ensure_model_directory()
    ticker = ticker.strip().upper()
    paths = get_paths(ticker)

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
        shuffle=False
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
            restore_best_weights=True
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
        callbacks=callbacks
    )

    actual_epochs = len(history.history["loss"])
    print(f"训练结束，实际完成 {actual_epochs} 轮（设定上限 {epochs} 轮）。")

    predictions = scaler_y.inverse_transform(
        model.predict(X_test_scaled, verbose=0)
    )

    mae = mean_absolute_error(y_test, predictions)
    print(f"测试集平均绝对误差 MAE：{mae:.2f}")

    save_training_artifacts(paths, model, scaler_x, scaler_y)

    return model, scaler_x, scaler_y


# =========================
# 功能二：预测下一交易日
# =========================

def predict_next_close(ticker):
    """加载已有模型，预测下一交易日收盘价。"""
    ticker = ticker.strip().upper()

    if not model_exists(ticker):
        print(f"未找到 {ticker} 的模型，开始自动训练。")
        train_model(ticker)

    model, scaler_x, scaler_y = load_training_artifacts(ticker)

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

    print(f"\n{'=' * 40}")
    print(f"{ticker} 预测结果")
    print("=" * 40)
    print(f"最新交易日：{latest_date}")
    print(f"最新收盘价：{latest_close:.2f}")
    print(f"下一交易日预测：{next_prediction:.2f}")
    print(f"预测涨跌：{change:+.2f}（{change_pct:+.2f}%）")
    print("=" * 40)

    return next_prediction


# =========================
# 功能三：增量更新模型
# =========================

def update_model(
    ticker,
    new_data_start="2024-01-01",
    fine_tune_epochs=10
):
    """加载旧模型，使用最新数据微调并覆盖保存。"""
    ticker = ticker.strip().upper()

    if not model_exists(ticker):
        raise FileNotFoundError(
            f"未找到 {ticker} 的完整模型文件，请先训练模型。"
        )

    model, scaler_x, scaler_y = load_training_artifacts(ticker)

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
        verbose=1
    )

    paths = get_paths(ticker)
    save_training_artifacts(paths, model, scaler_x, scaler_y)

    print("模型更新完成。")


# =========================
# 功能四：删除模型
# =========================

def list_models():
    """显示当前保存的所有模型文件。"""
    files = get_model_files()

    if not files:
        print("当前没有已保存的模型文件。")
        return []

    print(f"\n模型目录：{MODEL_DIR}")
    print(f"共发现 {len(files)} 个模型相关文件：")

    for index, file_path in enumerate(files, 1):
        print(f"{index}. {os.path.basename(file_path)}")

    return files


def delete_one_model(ticker):
    """删除指定股票的三个模型文件。"""
    ticker = ticker.strip().upper()
    paths = get_paths(ticker)

    existing_files = [
        path for path in paths.values() if os.path.exists(path)
    ]

    if not existing_files:
        print(f"未找到 {ticker} 的模型文件。")
        return

    print(f"即将删除 {ticker} 的以下文件：")

    for file_path in existing_files:
        print(f"- {os.path.basename(file_path)}")

    if not ask_yes_no("确认删除？"):
        print("已取消删除。")
        return

    delete_files(existing_files)


def delete_all_models():
    """删除所有模型文件。"""
    files = list_models()

    if not files:
        return

    if not ask_yes_no("确认删除以上全部模型文件？"):
        print("已取消删除。")
        return

    delete_files(files)


def delete_files(files):
    """批量删除文件，并统计结果。"""
    success_count = 0
    fail_count = 0

    for file_path in files:
        try:
            os.remove(file_path)
            print(f"已删除：{os.path.basename(file_path)}")
            success_count += 1
        except PermissionError:
            print(
                f"删除失败，文件被占用或权限不足："
                f"{os.path.basename(file_path)}"
            )
            fail_count += 1
        except Exception as error:
            print(
                f"删除失败：{os.path.basename(file_path)}，"
                f"错误：{error}"
            )
            fail_count += 1

    print(
        f"\n清理完成：成功 {success_count} 个，"
        f"失败 {fail_count} 个。"
    )


# =========================
# 菜单界面
# =========================

def show_menu():
    print(f"\n{'=' * 40}")
    print("股票模型管理工具")
    print(f"模型目录：{MODEL_DIR}")
    print("=" * 40)
    print("1. 预测下一交易日")
    print("2. 从头训练模型")
    print("3. 使用最新数据更新模型")
    print("4. 删除指定股票的模型")
    print("5. 删除全部模型")
    print("6. 查看已保存的模型")
    print("0. 退出程序")
    print("=" * 40)


def main():
    ensure_model_directory()

    while True:
        show_menu()
        choice = input("请选择功能：").strip()

        try:
            if choice == "0":
                print("程序已退出。")
                break

            elif choice == "1":
                ticker = input("请输入股票代码：")
                predict_next_close(ticker)

            elif choice == "2":
                ticker = input("请输入股票代码：")
                start_date = input(
                    "请输入训练开始日期（直接回车使用 2020-01-01）："
                ).strip() or "2020-01-01"

                epochs = ask_int("请输入最大训练轮数", 1000)

                # ---- 安全停止相关选项 ----
                use_early_stopping = ask_yes_no_default_yes(
                    "是否启用安全停止（验证损失不再改善时自动停止）？"
                )

                patience = 200
                min_delta = 0.0

                if use_early_stopping:
                    patience = ask_int("请输入等待轮数 patience", 200)
                    min_delta = ask_float(
                        "请输入最小改善幅度 min_delta", 0.0
                    )

                train_model(
                    ticker,
                    start_date=start_date,
                    epochs=epochs,
                    use_early_stopping=use_early_stopping,
                    patience=patience,
                    min_delta=min_delta
                )

            elif choice == "3":
                ticker = input("请输入股票代码：")
                start_date = input(
                    "请输入新数据开始日期"
                    "（直接回车使用 2024-01-01）："
                ).strip() or "2024-01-01"

                epochs = ask_int("请输入微调轮数", 10)

                update_model(
                    ticker,
                    new_data_start=start_date,
                    fine_tune_epochs=epochs
                )

            elif choice == "4":
                ticker = input("请输入要删除模型的股票代码：")
                delete_one_model(ticker)

            elif choice == "5":
                delete_all_models()

            elif choice == "6":
                list_models()

            else:
                print("无效选项，请重新输入。")

        except KeyboardInterrupt:
            print("\n操作已取消。")

        except Exception as error:
            print(f"运行失败：{error}")


if __name__ == "__main__":
    main()