# app.py
# Запуск: streamlit run app.py

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import sympy as sp
from math import sin, cos, exp, log, sqrt, pi
import time

# Настройка страницы
st.set_page_config(
    page_title="Численные методы - Интерактивный калькулятор",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# Стилизация
# ============================================================

st.markdown(
    """
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2c3e50;
        margin-top: 1rem;
        margin-bottom: 1rem;
    }
    .result-box {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .success-text {
        color: #27ae60;
        font-weight: bold;
    }
    .error-text {
        color: #e74c3c;
        font-weight: bold;
    }
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-header">📊 Численные методы — Интерактивный калькулятор</div>',
    unsafe_allow_html=True,
)

# ============================================================
# Боковая панель
# ============================================================

with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/math.png", width=80)
    st.markdown("## 📌 Навигация")

    task = st.selectbox(
        "Выберите задание",
        [
            "1. Решение СЛАУ (Гаусс, простая итерация)",
            "2. Решение СЛАУ (прогонка, Зейдель)",
            "3. Собственные значения (метод вращений)",
            "4. Нелинейное уравнение",
            "5. Интерполяция (Лагранж, Ньютон)",
            "6. Кубические сплайны",
            "7. Аппроксимация (МНК)",
            "8. Численное дифференцирование",
            "9. Численное интегрирование",
            "10. Задача Коши (Рунге-Кутта, Адамс)",
            "11. Краевая задача",
        ],
        index=0,
    )

    st.markdown("---")
    st.markdown("### ⚙️ Параметры точности")
    eps = st.number_input("Точность ε", value=0.01, format="%.6f", step=0.001)

    st.markdown("---")
    st.markdown("### 📈 Визуализация")
    show_animation = st.checkbox("Показывать анимацию итераций", value=True)
    plot_width = st.slider("Ширина графиков", 400, 1000, 700)

# ============================================================
# ЗАДАНИЕ 1: СЛАУ
# ============================================================


def task1_system():
    st.markdown(
        '<div class="sub-header">🎯 Решение систем линейных алгебраических уравнений</div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### 📝 Введите матрицу A и вектор b")

        n = st.number_input(
            "Размерность системы n", min_value=2, max_value=10, value=3, step=1
        )

        st.markdown("**Матрица A:**")
        A = np.zeros((n, n))
        cols = st.columns(n)
        for i in range(n):
            for j in range(n):
                with cols[j]:
                    val = st.number_input(
                        f"A[{i+1},{j+1}]",
                        value=1.0 if i == j else 0.0,
                        format="%.4f",
                        key=f"A_{i}_{j}",
                    )
                    A[i, j] = val

        st.markdown("**Вектор b:**")
        b = np.zeros(n)
        cols = st.columns(n)
        for i in range(n):
            with cols[i]:
                val = st.number_input(
                    f"b[{i+1}]", value=1.0, format="%.4f", key=f"b_{i}"
                )
                b[i] = val

        st.markdown("---")
        st.markdown("#### 🎲 Примеры для загрузки")

        examples = {
            "Пример 1 (3x3)": {
                "A": [[2, 1, -1], [-3, -1, 2], [-2, 1, 2]],
                "b": [8, -11, -3],
            },
            "Пример 2 (3x3)": {
                "A": [[1.61, 0.71, -0.05], [-1.03, -2.05, 0.87], [2.50, -3.12, -6.03]],
                "b": [0.44, -1.16, -7.50],
            },
            "Пример 3 (4x4)": {
                "A": [[8, -4, 0, 0], [-2, 6, -2, 0], [0, 2, 9, -5], [0, 0, -2, 6]],
                "b": [11, 5, 15.5, 9.5],
            },
        }

        selected_example = st.selectbox("Выберите пример", list(examples.keys()))
        if st.button("📥 Загрузить пример"):
            example = examples[selected_example]
            st.session_state["A_example"] = example["A"]
            st.session_state["b_example"] = example["b"]
            st.rerun()

    with col2:
        st.markdown("#### 🧮 Выберите метод решения")

        method1 = st.checkbox("Метод Гаусса", value=True)
        method2 = st.checkbox("Метод простой итерации", value=True)

        if method2:
            max_iter = st.number_input(
                "Максимум итераций", min_value=10, max_value=1000, value=100, step=10
            )

        solve_btn = st.button("🔍 РЕШИТЬ", type="primary", use_container_width=True)

    if solve_btn:
        with st.spinner("Вычисление..."):
            results = {}

            # Метод Гаусса
            if method1:
                st.markdown("---")
                st.markdown("### 📐 Метод Гаусса")

                A_g = A.copy()
                b_g = b.copy()
                n_g = len(b)

                # Прямой ход с визуализацией
                steps_data = []
                for k in range(n_g):
                    pivot = A_g[k, k]
                    for i in range(k + 1, n_g):
                        factor = A_g[i, k] / pivot
                        A_g[i] = A_g[i] - factor * A_g[k]
                        b_g[i] = b_g[i] - factor * b_g[k]
                    steps_data.append(
                        {"step": k + 1, "matrix": A_g.copy(), "vector": b_g.copy()}
                    )

                # Обратный ход
                x = np.zeros(n_g)
                for i in range(n_g - 1, -1, -1):
                    x[i] = b_g[i] - np.sum(A_g[i, i + 1 :] * x[i + 1 :])

                residual = b - A @ x
                residual_norm = np.max(np.abs(residual))

                col_res1, col_res2, col_res3 = st.columns(3)
                with col_res1:
                    st.metric("Норма невязки", f"{residual_norm:.2e}")
                with col_res2:
                    st.metric("Макс. невязка", f"{np.max(residual):.2e}")
                with col_res3:
                    st.metric("Решение", "✓ найдено")

                # Вывод решения в виде формул
                st.markdown("**Решение:**")
                for i, val in enumerate(x):
                    st.latex(f"x_{{{i+1}}} = {val:.8f}")

                # Визуализация невязки
                fig, ax = plt.subplots(figsize=(8, 4))
                bars = ax.bar(
                    range(1, n_g + 1), np.abs(residual), color=["#1f77b4"] * n_g
                )
                ax.axhline(y=eps, color="r", linestyle="--", label=f"ε = {eps}")
                ax.set_xlabel("Индекс переменной")
                ax.set_ylabel("|Невязка|")
                ax.set_title("Невязка решения")
                ax.legend()
                st.pyplot(fig)

                results["gauss"] = {"x": x, "residual_norm": residual_norm}

            # Метод простой итерации
            if method2:
                st.markdown("---")
                st.markdown("### 🔄 Метод простой итерации")

                # Приведение к виду x = Cx + d
                C = np.zeros((n, n))
                d_vec = np.zeros(n)

                for i in range(n):
                    if abs(A[i, i]) < 1e-12:
                        st.error(
                            f"Диагональный элемент A[{i},{i}] = 0. Метод не применим."
                        )
                        break
                    for j in range(n):
                        if i != j:
                            C[i, j] = -A[i, j] / A[i, i]
                    d_vec[i] = b[i] / A[i, i]

                # Проверка сходимости
                norm_inf = np.max(np.sum(np.abs(C), axis=1))
                st.info(f"Норма матрицы C ||C||∞ = {norm_inf:.6f}")
                if norm_inf < 1:
                    st.success("✅ Условие сходимости выполнено!")
                else:
                    st.warning("⚠️ Условие сходимости не гарантировано")

                # Итерации
                x_old = d_vec.copy()
                iter_data = []

                progress_bar = st.progress(0)
                status_text = st.empty()

                for iteration in range(1, max_iter + 1):
                    x_new = d_vec + C @ x_old
                    diff = np.max(np.abs(x_new - x_old))

                    iter_data.append({"k": iteration, "x": x_new.copy(), "diff": diff})

                    progress_bar.progress(min(iteration / max_iter, 1.0))
                    status_text.text(f"Итерация {iteration}: Δx = {diff:.2e}")

                    if diff < eps:
                        break
                    x_old = x_new

                progress_bar.empty()
                status_text.empty()

                residual = b - A @ x_new
                residual_norm = np.max(np.abs(residual))

                col_res1, col_res2, col_res3 = st.columns(3)
                with col_res1:
                    st.metric("Итераций", f"{iteration}")
                with col_res2:
                    st.metric("Норма невязки", f"{residual_norm:.2e}")
                with col_res3:
                    st.metric("Сходимость", "✓" if norm_inf < 1 else "⚠️")

                st.markdown("**Решение:**")
                for i, val in enumerate(x_new):
                    st.latex(f"x_{{{i+1}}} = {val:.8f}")

                # График сходимости
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

                diffs = [d["diff"] for d in iter_data]
                ax1.semilogy(range(1, len(diffs) + 1), diffs, "bo-", linewidth=2)
                ax1.axhline(y=eps, color="r", linestyle="--", label=f"ε = {eps}")
                ax1.set_xlabel("Номер итерации")
                ax1.set_ylabel("Δx")
                ax1.set_title("Сходимость метода")
                ax1.legend()
                ax1.grid(True, alpha=0.3)

                # Траектория решения
                if n >= 2:
                    x_traj = np.array([d["x"] for d in iter_data])
                    ax2.plot(
                        x_traj[:, 0], x_traj[:, 1], "bo-", linewidth=2, markersize=4
                    )
                    ax2.plot(
                        x_traj[0, 0], x_traj[0, 1], "go", markersize=10, label="Начало"
                    )
                    ax2.plot(
                        x_traj[-1, 0],
                        x_traj[-1, 1],
                        "r*",
                        markersize=15,
                        label="Решение",
                    )
                    ax2.set_xlabel("x₁")
                    ax2.set_ylabel("x₂")
                    ax2.set_title("Траектория итераций")
                    ax2.legend()
                    ax2.grid(True, alpha=0.3)

                st.pyplot(fig)

                # Таблица итераций
                if len(iter_data) <= 20:
                    df_iter = pd.DataFrame(iter_data)
                    df_iter["x"] = df_iter["x"].apply(
                        lambda x: f"[{', '.join([f'{v:.6f}' for v in x])}]"
                    )
                    st.dataframe(df_iter, use_container_width=True)
                else:
                    st.info(
                        f"Выполнено {len(iter_data)} итераций. Таблица слишком большая для отображения."
                    )

                results["iter"] = {
                    "x": x_new,
                    "residual_norm": residual_norm,
                    "iterations": iteration,
                }

            return results


# ============================================================
# ЗАДАНИЕ 4: Нелинейное уравнение
# ============================================================


def task4_nonlinear():
    st.markdown(
        '<div class="sub-header">🎯 Решение нелинейных уравнений</div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### 📝 Введите уравнение")

        expr_str = st.text_input("f(x) =", value="x**2 + 4*sin(x)")

        st.markdown("#### 📊 Интервал поиска")
        a = st.number_input("a (левая граница)", value=-2.0, format="%.4f")
        b = st.number_input("b (правая граница)", value=-1.0, format="%.4f")

        st.markdown("#### 🧮 Выберите методы")
        method_mpi = st.checkbox("Метод простой итерации", value=True)
        method_dih = st.checkbox("Метод дихотомии", value=True)
        method_newton = st.checkbox("Метод Ньютона", value=True)

        solve_btn = st.button("🔍 РЕШИТЬ", type="primary", use_container_width=True)

    with col2:
        # Предпросмотр функции
        st.markdown("#### 📈 График функции")

        try:
            x_sym = sp.Symbol("x")
            expr = sp.sympify(expr_str.replace("^", "**"))
            f_lambda = sp.lambdify(x_sym, expr, modules=["numpy"])

            x_plot = np.linspace(a, b, 500)
            y_plot = f_lambda(x_plot)

            fig, ax = plt.subplots(figsize=(6, 4))
            ax.plot(x_plot, y_plot, "b-", linewidth=2)
            ax.axhline(y=0, color="r", linestyle="--", alpha=0.7)
            ax.axvline(x=a, color="g", linestyle="--", alpha=0.5)
            ax.axvline(x=b, color="g", linestyle="--", alpha=0.5)
            ax.fill_between(
                x_plot, 0, y_plot, where=(y_plot > 0), color="green", alpha=0.3
            )
            ax.fill_between(
                x_plot, 0, y_plot, where=(y_plot < 0), color="red", alpha=0.3
            )
            ax.set_xlabel("x")
            ax.set_ylabel("f(x)")
            ax.set_title("График функции")
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)

        except Exception as e:
            st.error(f"Ошибка в выражении: {e}")

    if solve_btn:
        try:
            x_sym = sp.Symbol("x")
            expr = sp.sympify(expr_str.replace("^", "**"))
            f = sp.lambdify(x_sym, expr, modules=["numpy"])
            f_prime = sp.lambdify(x_sym, sp.diff(expr, x_sym), modules=["numpy"])
            f_dprime = sp.lambdify(x_sym, sp.diff(expr, x_sym, 2), modules=["numpy"])

            st.markdown("---")
            st.markdown("### 📊 Результаты")

            results = {}

            # Проверка наличия корня
            fa, fb = f(a), f(b)
            if fa * fb > 0:
                st.warning(
                    f"⚠️ На отрезке [{a}, {b}] нет гарантированного корня (f(a)·f(b) = {fa:.2e}·{fb:.2e} > 0)"
                )

            # Метод дихотомии
            if method_dih:
                st.markdown("#### 🔍 Метод половинного деления (дихотомия)")

                a_dih, b_dih = a, b
                iter_data = []

                for iteration in range(1, 100):
                    x_mid = (a_dih + b_dih) / 2
                    f_mid = f(x_mid)

                    iter_data.append(
                        {
                            "k": iteration,
                            "a": a_dih,
                            "b": b_dih,
                            "x": x_mid,
                            "f(x)": f_mid,
                            "length": abs(b_dih - a_dih),
                        }
                    )

                    if abs(b_dih - a_dih) < 2 * eps:
                        break

                    if f(a_dih) * f_mid < 0:
                        b_dih = x_mid
                    else:
                        a_dih = x_mid

                x_dih = (a_dih + b_dih) / 2
                st.latex(f"x^* = {x_dih:.10f}")
                st.latex(f"f(x^*) = {f(x_dih):.2e}")
                st.metric("Итераций", len(iter_data))

                # График сходимости
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

                lengths = [d["length"] for d in iter_data]
                ax1.semilogy(range(1, len(lengths) + 1), lengths, "bo-", linewidth=2)
                ax1.set_xlabel("Итерация")
                ax1.set_ylabel("Длина отрезка")
                ax1.set_title("Сужение отрезка")
                ax1.grid(True, alpha=0.3)

                # Визуализация итераций
                xs = [d["x"] for d in iter_data]
                fs = [d["f(x)"] for d in iter_data]
                ax2.plot(range(1, len(xs) + 1), fs, "ro-", linewidth=2)
                ax2.axhline(y=0, color="k", linestyle="--")
                ax2.set_xlabel("Итерация")
                ax2.set_ylabel("f(x)")
                ax2.set_title("Значение функции на итерациях")
                ax2.grid(True, alpha=0.3)

                st.pyplot(fig)

                # Таблица
                df_dih = pd.DataFrame(iter_data)
                st.dataframe(df_dih, use_container_width=True)

                results["dih"] = {"x": x_dih, "iterations": len(iter_data)}

            # Метод простой итерации
            if method_mpi:
                st.markdown("#### 🔄 Метод простой итерации")

                # Подбор λ
                lambda_val = st.slider(
                    "Параметр λ (для метода x = x - λ·f(x))",
                    min_value=0.01,
                    max_value=1.0,
                    value=0.3,
                    step=0.01,
                )

                x0 = (a + b) / 2
                x_old = x0
                iter_data = []

                for iteration in range(1, 200):
                    x_new = x_old - lambda_val * f(x_old)
                    error = abs(x_new - x_old)

                    iter_data.append(
                        {
                            "k": iteration,
                            "x": x_old,
                            "x_next": x_new,
                            "Δx": error,
                            "f(x)": f(x_old),
                        }
                    )

                    if error < eps:
                        break
                    x_old = x_new

                x_mpi = x_new
                st.latex(f"x^* = {x_mpi:.10f}")
                st.latex(f"f(x^*) = {f(x_mpi):.2e}")
                st.metric("Итераций", len(iter_data))
                st.metric("λ", f"{lambda_val}")

                # График сходимости
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

                errors = [d["Δx"] for d in iter_data]
                ax1.semilogy(range(1, len(errors) + 1), errors, "bo-", linewidth=2)
                ax1.axhline(y=eps, color="r", linestyle="--", label=f"ε = {eps}")
                ax1.set_xlabel("Итерация")
                ax1.set_ylabel("Δx")
                ax1.set_title("Сходимость метода")
                ax1.legend()
                ax1.grid(True, alpha=0.3)

                fx_vals = [d["f(x)"] for d in iter_data]
                ax2.plot(range(1, len(fx_vals) + 1), fx_vals, "ro-", linewidth=2)
                ax2.axhline(y=0, color="k", linestyle="--")
                ax2.set_xlabel("Итерация")
                ax2.set_ylabel("f(x)")
                ax2.set_title("Значение функции")
                ax2.grid(True, alpha=0.3)

                st.pyplot(fig)

                results["mpi"] = {"x": x_mpi, "iterations": len(iter_data)}

            # Метод Ньютона
            if method_newton:
                st.markdown("#### 📐 Метод Ньютона (касательных)")

                # Выбор начального приближения
                if f(a) * f_dprime(a) > 0:
                    x0 = a
                    st.info(f"Выбрано x₀ = a = {a} (f(a)·f''(a) > 0)")
                elif f(b) * f_dprime(b) > 0:
                    x0 = b
                    st.info(f"Выбрано x₀ = b = {b} (f(b)·f''(b) > 0)")
                else:
                    x0 = (a + b) / 2
                    st.info(f"Выбрано x₀ = (a+b)/2 = {x0}")

                x = x0
                iter_data = []

                for iteration in range(1, 100):
                    fx = f(x)
                    fpx = f_prime(x)

                    if abs(fpx) < 1e-12:
                        st.error("Производная близка к нулю")
                        break

                    x_new = x - fx / fpx
                    error = abs(x_new - x)

                    iter_data.append(
                        {
                            "k": iteration,
                            "x": x,
                            "f(x)": fx,
                            "f'(x)": fpx,
                            "x_next": x_new,
                            "Δx": error,
                        }
                    )

                    if error < eps:
                        break
                    x = x_new

                x_newton = x_new
                st.latex(f"x^* = {x_newton:.10f}")
                st.latex(f"f(x^*) = {f(x_newton):.2e}")
                st.metric("Итераций", len(iter_data))

                # График сходимости
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

                errors = [d["Δx"] for d in iter_data]
                ax1.semilogy(range(1, len(errors) + 1), errors, "bo-", linewidth=2)
                ax1.axhline(y=eps, color="r", linestyle="--", label=f"ε = {eps}")
                ax1.set_xlabel("Итерация")
                ax1.set_ylabel("Δx")
                ax1.set_title("Сходимость (квадратичная)")
                ax1.legend()
                ax1.grid(True, alpha=0.3)

                # Анимация касательных
                x_plot = np.linspace(a - 0.5, b + 0.5, 500)
                y_plot = f(x_plot)

                fig2, ax = plt.subplots(figsize=(10, 6))

                for i, data in enumerate(iter_data[: min(5, len(iter_data))]):
                    x0_val = data["x"]
                    y0_val = data["f(x)"]
                    slope = data["f'(x)"]

                    x_tan = np.array([x0_val - 1, x0_val + 1])
                    y_tan = y0_val + slope * (x_tan - x0_val)

                    ax.plot(
                        x_tan,
                        y_tan,
                        "--",
                        linewidth=1.5,
                        alpha=0.5,
                        label=f"Касательная {i+1}" if i < 3 else "",
                    )

                ax.plot(x_plot, y_plot, "b-", linewidth=2, label="f(x)")
                ax.axhline(y=0, color="k", linestyle="-", alpha=0.5)
                ax.set_xlabel("x")
                ax.set_ylabel("f(x)")
                ax.set_title("Касательные метода Ньютона")
                ax.legend()
                ax.grid(True, alpha=0.3)
                st.pyplot(fig2)

                results["newton"] = {"x": x_newton, "iterations": len(iter_data)}

            # Сравнение методов
            if len(results) > 1:
                st.markdown("---")
                st.markdown("### 📊 Сравнение методов")

                comp_data = []
                for name, res in results.items():
                    comp_data.append(
                        {
                            "Метод": name.upper(),
                            "x*": f"{res['x']:.8f}",
                            "Итераций": res["iterations"],
                        }
                    )

                st.dataframe(pd.DataFrame(comp_data), use_container_width=True)

        except Exception as e:
            st.error(f"Ошибка: {e}")


# ============================================================
# ЗАДАНИЕ 5: Интерполяция
# ============================================================


def task5_interpolation():
    st.markdown(
        '<div class="sub-header">🎯 Интерполяция многочленами Лагранжа и Ньютона</div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### 📝 Введите узлы интерполяции")

        input_method = st.radio(
            "Способ ввода", ["Табличный", "Функция + равномерные узлы"]
        )

        if input_method == "Табличный":
            n_nodes = st.number_input(
                "Количество узлов", min_value=2, max_value=20, value=6, step=1
            )

            xs = []
            ys = []

            cols_x = st.columns(n_nodes)
            cols_y = st.columns(n_nodes)

            for i in range(n_nodes):
                with cols_x[i]:
                    x_val = st.number_input(
                        f"x{i}", value=0.18 + i * 0.006, format="%.6f", key=f"x_{i}"
                    )
                    xs.append(x_val)
                with cols_y[i]:
                    y_val = st.number_input(
                        f"y{i}", value=5.6 - i * 0.13, format="%.6f", key=f"y_{i}"
                    )
                    ys.append(y_val)
        else:
            expr_str = st.text_input("f(x) =", value="sin(x)")
            n_nodes = st.number_input(
                "Количество узлов", min_value=2, max_value=30, value=10, step=1
            )
            x_min = st.number_input("x_min", value=0.0, format="%.4f")
            x_max = st.number_input("x_max", value=3.14, format="%.4f")

            try:
                x_sym = sp.Symbol("x")
                expr = sp.sympify(expr_str.replace("^", "**"))
                f_func = sp.lambdify(x_sym, expr, modules=["numpy"])

                xs = np.linspace(x_min, x_max, n_nodes)
                ys = f_func(xs)

                st.success(f"Сгенерировано {n_nodes} узлов")
            except Exception as e:
                st.error(f"Ошибка: {e}")
                return

        x_star = st.number_input(
            "Точка x* для интерполяции", value=0.1875, format="%.6f"
        )

        solve_btn = st.button(
            "🔍 ИНТЕРПОЛИРОВАТЬ", type="primary", use_container_width=True
        )

    with col2:
        # Предпросмотр данных
        st.markdown("#### 📊 Исходные данные")
        df_preview = pd.DataFrame({"x": xs, "y": ys})
        st.dataframe(df_preview, use_container_width=True)

        # Предварительный график
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(xs, ys, "ro", markersize=8, label="Узлы")
        ax.plot(xs, ys, "b--", alpha=0.5)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title("Исходные данные")
        ax.legend()
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)

    if solve_btn:
        st.markdown("---")
        st.markdown("### 📐 Результаты интерполяции")

        xs_arr = np.array(xs)
        ys_arr = np.array(ys)

        # Многочлен Лагранжа
        def lagrange(x, xs, ys):
            n = len(xs)
            result = 0
            for i in range(n):
                term = ys[i]
                for j in range(n):
                    if j != i:
                        term *= (x - xs[j]) / (xs[i] - xs[j])
                result += term
            return result

        # Коэффициенты Ньютона
        def newton_coeffs(xs, ys):
            n = len(xs)
            dd = np.zeros((n, n))
            dd[:, 0] = ys
            for j in range(1, n):
                for i in range(n - j):
                    dd[i, j] = (dd[i + 1, j - 1] - dd[i, j - 1]) / (xs[i + j] - xs[i])
            return dd[0, :]

        L_val = lagrange(x_star, xs_arr, ys_arr)
        coeffs = newton_coeffs(xs_arr, ys_arr)

        # Построение многочлена Ньютона
        def newton_poly(x, xs, coeffs):
            n = len(coeffs)
            result = coeffs[0]
            prod = 1
            for i in range(1, n):
                prod *= x - xs[i - 1]
                result += coeffs[i] * prod
            return result

        N_val = newton_poly(x_star, xs_arr, coeffs)

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Лагранж L(x*)", f"{L_val:.10f}")
        with col2:
            st.metric("Ньютон N(x*)", f"{N_val:.10f}")
        with col3:
            delta = abs(L_val - N_val)
            st.metric("|L - N|", f"{delta:.2e}")

        # Построение графика
        x_plot = np.linspace(
            min(xs_arr) - 0.05 * (max(xs_arr) - min(xs_arr)),
            max(xs_arr) + 0.05 * (max(xs_arr) - min(xs_arr)),
            500,
        )
        y_lagrange = [lagrange(x, xs_arr, ys_arr) for x in x_plot]

        fig = go.Figure()

        fig.add_trace(
            go.Scatter(
                x=x_plot,
                y=y_lagrange,
                mode="lines",
                name="Интерполяционный многочлен",
                line=dict(color="blue", width=2),
            )
        )

        fig.add_trace(
            go.Scatter(
                x=xs_arr,
                y=ys_arr,
                mode="markers",
                name="Узлы",
                marker=dict(color="red", size=10, symbol="circle"),
            )
        )

        fig.add_trace(
            go.Scatter(
                x=[x_star],
                y=[L_val],
                mode="markers",
                name=f"x* = {x_star}",
                marker=dict(color="green", size=15, symbol="star"),
            )
        )

        fig.update_layout(
            title="Интерполяция многочленами Лагранжа и Ньютона",
            xaxis_title="x",
            yaxis_title="y",
            hovermode="closest",
            width=plot_width,
            height=500,
        )

        st.plotly_chart(fig, use_container_width=True)

        # Вывод многочлена
        with st.expander("📜 Формула интерполяционного многочлена"):
            # Лагранж
            st.markdown("**Многочлен Лагранжа:**")
            terms = []
            for i in range(len(xs_arr)):
                factors = [
                    f"(x - {xs_arr[j]:.4f})/({xs_arr[i]:.4f} - {xs_arr[j]:.4f})"
                    for j in range(len(xs_arr))
                    if j != i
                ]
                terms.append(f"{ys_arr[i]:.6f}·" + "·".join(factors))
            st.latex(
                "L(x) = " + " + ".join(terms[:3]) + (" + ..." if len(terms) > 3 else "")
            )

            # Ньютон
            st.markdown("**Многочлен Ньютона:**")
            terms_n = [f"{coeffs[0]:.6f}"]
            for i in range(1, len(coeffs)):
                factors = "".join([f"(x - {xs_arr[j]:.4f})" for j in range(i)])
                sign = "+" if coeffs[i] >= 0 else ""
                terms_n.append(f"{sign}{coeffs[i]:.6f}·{factors}")
            st.latex("N(x) = " + " ".join(terms_n))


# ============================================================
# ЗАДАНИЕ 10: Задача Коши
# ============================================================


def task10_cauchy():
    st.markdown(
        '<div class="sub-header">🎯 Задача Коши (ОДУ)</div>', unsafe_allow_html=True
    )

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("#### 📝 Введите дифференциальное уравнение")
        expr_str = st.text_input("y' = f(x, y) =", value="cos(2*x + y) + 1.5*(x - y)")

        st.markdown("#### 📊 Параметры")
        x0 = st.number_input("x₀", value=0.0, format="%.4f")
        y0 = st.number_input("y₀", value=0.0, format="%.4f")
        x_end = st.number_input("x_end (конечная точка)", value=1.0, format="%.4f")
        h = st.number_input("Шаг h", value=0.1, format="%.4f", step=0.01)

        solve_btn = st.button("🔍 РЕШИТЬ", type="primary", use_container_width=True)

    with col2:
        st.markdown("#### ℹ️ О методах")
        st.info("""
        **Метод Рунге-Кутты 4-го порядка:**
        - Высокая точность (4-й порядок)
        - Используется для первых 4 шагов
        
        **Метод Адамса (экстраполяционный):**
        - Многошаговый метод
        - Использует предыдущие значения
        - Эффективен для большого числа шагов
        """)

    if solve_btn:
        try:
            x_sym = sp.Symbol("x")
            y_sym = sp.Symbol("y")
            expr = sp.sympify(expr_str.replace("^", "**"))
            f_func = sp.lambdify((x_sym, y_sym), expr, modules=["numpy"])

            X = [x0]
            Y = [y0]

            st.markdown("---")
            st.markdown("### 📊 Результаты")

            # Метод Рунге-Кутты
            st.markdown("#### 🔄 Метод Рунге-Кутты 4-го порядка")

            x_curr, y_curr = x0, y0
            rk_data = []

            progress_bar = st.progress(0)

            steps = int((x_end - x0) / h)
            for step in range(steps):
                k1 = h * f_func(x_curr, y_curr)
                k2 = h * f_func(x_curr + h / 2, y_curr + k1 / 2)
                k3 = h * f_func(x_curr + h / 2, y_curr + k2 / 2)
                k4 = h * f_func(x_curr + h, y_curr + k3)

                y_next = y_curr + (k1 + 2 * k2 + 2 * k3 + k4) / 6
                x_next = x_curr + h

                rk_data.append(
                    {
                        "step": step + 1,
                        "x": x_next,
                        "y": y_next,
                        "k1": k1,
                        "k2": k2,
                        "k3": k3,
                        "k4": k4,
                    }
                )

                X.append(x_next)
                Y.append(y_next)
                x_curr, y_curr = x_next, y_next

                progress_bar.progress((step + 1) / steps)

            progress_bar.empty()

            st.latex(f"y({x_end}) = {Y[-1]:.10f}")

            # График решения
            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=X,
                    y=Y,
                    mode="lines+markers",
                    name="Численное решение",
                    line=dict(color="blue", width=2),
                    marker=dict(size=6, color="red"),
                )
            )

            fig.update_layout(
                title=f"Решение задачи Коши: y' = {expr_str}",
                xaxis_title="x",
                yaxis_title="y",
                hovermode="closest",
                width=plot_width,
                height=500,
            )

            st.plotly_chart(fig, use_container_width=True)

            # Таблица значений
            df_rk = pd.DataFrame(rk_data)
            st.dataframe(df_rk, use_container_width=True)

            # Поле направлений
            st.markdown("#### 🧭 Поле направлений")

            x_grid = np.linspace(x0, x_end, 20)
            y_grid = np.linspace(min(Y) - 0.5, max(Y) + 0.5, 20)
            X_grid, Y_grid = np.meshgrid(x_grid, y_grid)

            U = np.ones_like(X_grid)
            V = np.array([[f_func(x, y) for x in x_grid] for y in y_grid])

            fig, ax = plt.subplots(figsize=(10, 6))
            ax.quiver(X_grid, Y_grid, U, V, alpha=0.6)
            ax.plot(X, Y, "r-", linewidth=2, label="Решение")
            ax.plot(X, Y, "ro", markersize=4)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            ax.set_title("Поле направлений и решение")
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)

        except Exception as e:
            st.error(f"Ошибка: {e}")


# ============================================================
# Главный роутер
# ============================================================

if task.startswith("1"):
    task1_system()
elif task.startswith("2"):
    task1_system()  # Можно расширить для задания 2
elif task.startswith("3"):
    st.info("Задание 3 будет добавлено в следующей версии")
elif task.startswith("4"):
    task4_nonlinear()
elif task.startswith("5"):
    task5_interpolation()
elif task.startswith("6"):
    st.info("Задание 6 будет добавлено в следующей версии")
elif task.startswith("7"):
    st.info("Задание 7 будет добавлено в следующей версии")
elif task.startswith("8"):
    st.info("Задание 8 будет добавлено в следующей версии")
elif task.startswith("9"):
    st.info("Задание 9 будет добавлено в следующей версии")
elif task.startswith("10"):
    task10_cauchy()
elif task.startswith("11"):
    st.info("Задание 11 будет добавлено в следующей версии")

st.markdown("---")
st.markdown("### 📞 Нужна помощь?")
st.markdown("""
- Для ввода функций используйте синтаксис Python: `x**2`, `sin(x)`, `exp(x)`, `log(x)`
- Доступные функции: `sin, cos, tan, exp, log, sqrt, abs`
- Матрицы можно редактировать в таблицах
- Графики интерактивны — можно приближать, масштабировать
""")
