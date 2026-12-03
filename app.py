"""Графический интерфейс (Streamlit) для ООП-каркаса оценки неопределённости."""
import hashlib
import inspect
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import data_sources as D
import experiment as E
import metrics as M
from estimators.gini import GiniEstimator
from factory import EstimatorFactory

st.set_page_config(page_title="Доверие к классификатору", page_icon="🧠", layout="wide")

# ---------- палитра (категориальная, фиксированный порядок: цвет принадлежит методу) ----------
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
COL = {"ensemble_mi": "#2a78d6", "ensemble_entropy": "#eb6834", "entropy": "#1baf7a", "maxprob": "#eda100",
       "margin": "#e87ba4", "conformal": "#008300", "gini": "#6250d6"}
MARK = {"ensemble_mi": "o", "ensemble_entropy": "s", "entropy": "^", "maxprob": "D", "margin": "v",
        "conformal": "P", "gini": "X"}
BEFORE, AFTER = "#eb6834", "#2a78d6"

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "text.color": INK, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "font.size": 10, "legend.frameon": False,
    "font.family": "DejaVu Sans",
})

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1250px;}
.hero {background: linear-gradient(135deg, #eaf2fc 0%, #f3effa 100%); border: 1px solid #d9e6f7;
       border-radius: 16px; padding: 22px 28px; margin-bottom: 14px;}
.hero-title {font-size: 1.95rem; font-weight: 700; letter-spacing: -0.01em; line-height: 1.2;}
.hero-sub {color: #52514e; margin-top: 6px; font-size: 1.02rem; max-width: 820px;}
.step {display: flex; align-items: center; gap: 9px; font-weight: 700; font-size: 1.02rem; margin: 18px 0 6px;}
.step b {display: inline-flex; width: 24px; height: 24px; border-radius: 50%; background: #2a78d6; color: #fff;
         align-items: center; justify-content: center; font-size: .82rem;}
.pill {display: inline-block; padding: 3px 12px; border-radius: 999px; background: #eceae5; margin-right: 6px;
       font-size: .85rem; color: #33322f;}
.takeaway {border-left: 4px solid #2a78d6; background: #eef4fc; padding: 10px 16px; border-radius: 0 10px 10px 0;
           margin: 4px 0 16px; color: #1c2b3d;}
.hint {color: #52514e; font-size: .93rem; margin-bottom: .4rem;}
.status {border-radius: 12px; padding: 12px 16px; font-weight: 600; font-size: 1.05rem; margin-bottom: 10px;
         border: 1px solid;}
.status small {display: block; font-weight: 400; font-size: .88rem; margin-top: 2px; color: #33322f;}
.s-ok {background: #e7f6ef; border-color: #1baf7a;}
.s-warn {background: #fff5dd; border-color: #eda100;}
.s-bad {background: #fdecec; border-color: #e34948;}
div[data-testid="stMetric"] {background: #ffffff; border-radius: 12px; box-shadow: 0 1px 2px rgba(0,0,0,.04);}
button[data-baseweb="tab"] {font-weight: 600; font-size: 1rem;}
section[data-testid="stSidebar"] {border-right: 1px solid #e4e3df;}
</style>
""", unsafe_allow_html=True)


def hero():
    st.markdown(
        '<div class="hero"><div class="hero-title">Насколько можно доверять классификатору?</div>'
        '<div class="hero-sub">Модель выдаёт не только ответ, но и уверенность. Здесь видно, где она ошибается, '
        'оставаясь уверенной, и какие методы помогают такие случаи находить заранее.</div></div>',
        unsafe_allow_html=True)


def step(n, text):
    st.markdown(f'<div class="step"><b>{n}</b>{text}</div>', unsafe_allow_html=True)


def takeaway(text):
    html = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    st.markdown(f'<div class="takeaway">{html}</div>', unsafe_allow_html=True)


def fmt(x, d=3):
    return f"{x:.{d}f}".replace(".", ",")


# ---------- боковая панель ----------
with st.sidebar:
    st.markdown("### 🧠 Параметры")
    step(1, "Данные")
    source = st.radio("Источник", ["Встроенные наборы", "Свой CSV (таблица)", "МРТ-снимки (папка)"],
                      label_visibility="collapsed")
    load_args, ds_key, hint = None, None, None
    if source == "Встроенные наборы":
        name = st.selectbox("Набор данных", list(D.BUILTIN), label_visibility="collapsed")
        load_args, ds_key = ("builtin", name), f"builtin|{name}"
    elif source == "Свой CSV (таблица)":
        up = st.file_uploader("CSV-файл", type=["csv", "txt"],
                              help="Строки – объекты, столбцы – числовые признаки и один столбец с классом.")
        if up is not None:
            data = up.getvalue()
            try:
                cols = D.csv_columns(data)
                target = st.selectbox("Столбец с классом", cols, index=len(cols) - 1)
                drop = tuple(st.multiselect("Исключить столбцы (id, имена файлов…)", [c for c in cols if c != target]))
                load_args = ("csv", data, target, drop, os.path.splitext(up.name)[0])
                ds_key = f"csv|{hashlib.md5(data).hexdigest()}|{target}|{drop}"
            except Exception as e:
                hint = f"Не удалось прочитать файл: {e}"
        else:
            hint = "Загрузите CSV-файл в боковой панели: строки – объекты, столбцы – признаки и столбец с классом."
    else:
        path = st.text_input("Папка со снимками", placeholder=r"C:\Users\...\brain_mri",
                             help="Внутри – подпапки по классам (glioma, meningioma, notumor …). "
                                  "Подпапки Training/Testing тоже поддерживаются: классы объединяются.")
        per_class = st.slider("Снимков на класс (не больше)", 50, 800, 250, step=50)
        size = st.select_slider("Размер снимка, px", [32, 48, 64, 96], value=64)
        if path.strip():
            load_args, ds_key = ("images", path.strip(), size, per_class), f"images|{path.strip()}|{size}|{per_class}"
        else:
            hint = "Укажите папку со снимками: папка/класс_1/*.jpg, папка/класс_2/*.jpg …"

    step(2, "Модель")
    model_name = st.selectbox("Классификатор", list(E.MODELS), label_visibility="collapsed")
    calibrate = st.toggle("Исправить переуверенность (калибровка)", value=True,
                          help="Температурное масштабирование: подгоняет вероятности под реальную долю верных ответов. "
                               "Реализовано как декоратор TemperatureScaling.")

    step(3, "Как искать сомнительные ответы")
    chosen = st.multiselect("Методы", list(E.LABELS), default=["ensemble_mi", "ensemble_entropy", "entropy", "maxprob"],
                            format_func=lambda k: E.LABELS[k], label_visibility="collapsed")
    with st.expander("Дополнительные настройки"):
        n_members = st.slider("Размер ансамбля", 5, 40, 15, step=5)
        alpha = st.slider("Конформный уровень α", 0.02, 0.30, 0.10, step=0.01,
                          help="Допустимая доля ошибок конформного метода: 0,10 означает гарантию покрытия 90 %.")
        seed = st.number_input("Seed разбиения", min_value=0, value=42, step=1)
        st.caption("Данные делятся на обучающую (50 %), калибровочную (20 %) и тестовую (30 %) части.")
        if st.button("Сбросить кэш", help="Если вы изменили файлы в папке или CSV."):
            st.cache_data.clear(); st.cache_resource.clear()

hero()

if not chosen or load_args is None:
    st.info(hint or "Выберите хотя бы один метод в боковой панели.")
    st.stop()


@st.cache_data(show_spinner="Читаю данные…")
def load_dataset(args):
    kind = args[0]
    if kind == "builtin":
        return D.load_builtin(args[1])
    if kind == "csv":
        return D.load_csv(args[1], args[2], args[3], args[4])
    return D.load_images(args[1], args[2], args[3])


try:
    ds = load_dataset(load_args)
except D.DataMissing:
    with st.container(border=True):
        st.markdown("### 🧠 Данные по раку мозга ещё не добавлены")
        st.markdown(
            "Этот набор встроен в проект, но сами данные нужно положить один раз (в проект их не включили, "
            "потому что медицинские наборы скачиваются отдельно из первоисточника).")
        st.markdown("**1.** Скачайте набор, например на Kaggle по запросу *«Brain Tumor MRI Dataset»* "
                    "(папки по классам) или таблицу признаков МРТ в формате CSV.")
        st.markdown("**2.** Положите файлы в эту папку проекта:")
        st.code(D.BRAIN_DIR, language="text")
        st.markdown("**3.** Нажмите кнопку ниже, остальное приложение сделает само.")
        st.caption("Подойдут два формата: подпапки со снимками по классам (glioma, meningioma, notumor …) "
                   "или один CSV с числовыми признаками и столбцом класса. Подробности в README.txt внутри папки.")
        st.button("🔄 Проверить снова", type="primary")
    st.caption("Пока можно открыть другой набор в боковой панели, например Digits.")
    st.stop()
except Exception as e:
    st.error(str(e))
    st.stop()


@st.cache_resource(show_spinner=False)
def get_result(ds_key, _ds, model_name, calibrate, chosen, n_members, alpha, seed):
    return E.run(_ds, model_name, calibrate, list(chosen), n_members, alpha, seed)


with st.spinner("Обучаю модель и считаю оценки неопределённости…"):
    try:
        R = get_result(ds_key, ds, model_name, calibrate, tuple(chosen), n_members, alpha, int(seed))
    except Exception as e:
        st.error(f"Не удалось обучить модель: {e}")
        st.stop()

cur, raw = R.stats["cal" if calibrate else "raw"], R.stats["raw"]

st.markdown(
    f'<span class="pill">📂 {ds.label}</span><span class="pill">🤖 {model_name}</span>'
    f'<span class="pill">{"✅ с калибровкой" if calibrate else "без калибровки"}</span>'
    f'<span class="pill">тест: {len(R.y_idx)} объектов</span><span class="pill">классов: {len(R.class_names)}</span>',
    unsafe_allow_html=True)
for note in ds.notes:
    st.caption(note)
st.write("")

# ---------- итог простыми словами ----------
valid = [k for k in chosen if not np.isnan(R.scores[k]["auroc"])]
lines = [f"🎯 Модель права в **{cur['acc'] * 100:.0f} %** случаев ({int(round(cur['acc'] * len(R.y_idx)))} из {len(R.y_idx)} тестовых объектов)."]
if calibrate:
    better = R.stats["cal"]["ece"] < R.stats["raw"]["ece"]
    lines.append(f"📏 Калибровка: ECE {fmt(raw['ece'])} → {fmt(R.stats['cal']['ece'])}. "
                 + ("Уверенность стала честнее." if better else "В этом случае калибровка не помогла, и это тоже вывод."))
if valid:
    best = max(valid, key=lambda k: R.scores[k]["auroc"])
    lines.append(f"🔎 Ошибки лучше всех находит **{E.LABELS[best]}** (AUROC {fmt(R.scores[best]['auroc'], 2)}). "
                 f"Если отказаться от 20 % самых неуверенных ответов, точность вырастет с {fmt(cur['acc'])} "
                 f"до {fmt(R.scores[best]['acc80'])}.")
elif (R.correct).all():
    lines.append("🔎 На тесте модель не ошиблась ни разу, поэтому сравнить методы поиска ошибок нельзя.")
with st.container(border=True):
    st.markdown("**Итог**")
    for ln in lines:
        st.markdown(ln)

# ---------- показатели ----------
c1, c2, c3, c4, c5 = st.columns(5)
d = (lambda k: f"{cur[k] - raw[k]:+.3f} к исходной") if calibrate else (lambda k: None)
c1.metric("Точность", f"{cur['acc']:.3f}", border=True, help="Доля верных ответов на тестовых объектах.")
c2.metric("ECE", f"{cur['ece']:.3f}", d("ece"), delta_color="inverse", border=True,
          help="Ошибка калибровки: насколько заявленная уверенность расходится с реальной долей верных ответов. Меньше – лучше.")
c3.metric("Оценка Брайера", f"{cur['brier']:.3f}", d("brier"), delta_color="inverse", border=True,
          help="Средний квадрат ошибки вероятностей. Меньше – лучше.")
c4.metric("NLL", f"{cur['nll']:.3f}", d("nll"), delta_color="inverse", border=True,
          help="Штраф за уверенные ошибки: чем увереннее неверный ответ, тем он больше. Меньше – лучше.")
c5.metric("Температура T", f"{R.T:.2f}" if calibrate else "–", border=True,
          help="T > 1 смягчает вероятности (модель была переуверена), T < 1 делает их острее.")

with st.expander("❓ Что означают эти показатели"):
    st.markdown("""
- **Калибровка** – согласие между уверенностью и реальностью. Если модель говорит «90 %», она должна быть права примерно в 90 % случаев.
- **Неопределённость** – число от 0 до 1 для каждого объекта: чем больше, тем меньше уверенности в ответе.
- **AUROC** – насколько хорошо неопределённость отделяет ошибки от верных ответов. 0,5 – случайно, 1,0 – идеально.
- **Покрытие** – доля ответов, которые мы оставляем, отбрасывая самых неуверенных. Покрытие 0,8 значит, что 20 % сомнительных ответов отправлены на проверку.
- **Алеаторная неопределённость** – шум в самих данных, её не убрать. **Эпистемическая** – недостаток знаний модели, её можно уменьшить новыми данными.
""")

tabs = st.tabs(["📈 Калибровка", "⚖️ Сравнение методов", "🔬 Типы неопределённости", "🔍 Разбор объекта", "🧩 Архитектура"])

# ---------- 1. Калибровка ----------
with tabs[0]:
    takeaway("**Что показывает:** совпадает ли уверенность модели с реальной долей верных ответов. "
             "Точки на диагонали – идеально, ниже диагонали – модель переуверена.")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.9), sharey=True)
    for ax, key, title, color in [(axes[0], "raw", "До калибровки", BEFORE), (axes[1], "cal", "После калибровки", AFTER)]:
        proba = R.proba_raw if key == "raw" else R.proba_cal
        xs, ys, ns = E.reliability(proba, R.y_idx)
        ax.plot([0, 1], [0, 1], ls="--", color=INK2, lw=1, label="идеальная калибровка")
        ax.plot(xs, ys, color=color, lw=2, marker="o", ms=6, mec=SURFACE, mew=1.5, label="модель")
        ax.set_title(f"{title}  (ECE {R.stats[key]['ece']:.3f})", loc="left")
        ax.set_xlabel("Средняя уверенность")
        ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02)
        ax.legend(loc="upper left", fontsize=8.5)
    axes[0].set_ylabel("Доля верных предсказаний")
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)
    tbl = pd.DataFrame({"До калибровки": R.stats["raw"], "После калибровки": R.stats["cal"]}).rename(
        index={"acc": "Точность", "ece": "ECE", "brier": "Оценка Брайера", "nll": "NLL"})
    st.dataframe(tbl.style.format("{:.3f}"), width="stretch")
    if R.stats["cal"]["ece"] > R.stats["raw"]["ece"]:
        st.caption("Здесь калибровка ухудшила ECE: температурное масштабирование не всегда помогает, "
                   "например для деревьев с вероятностями, близкими к 0 и 1. Это тоже результат для обсуждения в работе.")

# ---------- 2. Сравнение методов ----------
with tabs[1]:
    takeaway("**Что показывает:** какой метод лучше находит сомнительные ответы. Объекты упорядочены по неопределённости, "
             "мы оставляем самых уверенных. **Чем выше кривая, тем лучше метод.**")
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("##### Точность при отсеве неуверенных")
        fig, ax = plt.subplots(figsize=(6.4, 4.6))
        ax.axhline(cur["acc"], color=INK2, lw=1, ls=":")
        ax.text(0.3, cur["acc"], "без отсева", va="bottom", ha="left", fontsize=8, color=INK2)
        for k in chosen:
            g, a = R.scores[k]["curve"]
            ax.plot(g, a, color=COL[k], lw=2, marker=MARK[k], ms=5, mec=SURFACE, mew=1, label=E.LABELS[k])
        ax.set_xlabel("Доля оставленных ответов (покрытие)")
        ax.set_ylabel("Точность на оставленных")
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, fontsize=8)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
    with right:
        cov = st.slider("Сколько ответов оставить", 0.3, 1.0, 0.8, step=0.05,
                        help="0,8 – отправить 20 % самых сомнительных ответов на ручную проверку.")
        st.markdown(f"##### Точность при покрытии {fmt(cov, 2)}")
        vals = {k: M.accuracy_at_coverage(R.scores[k]["u"], R.correct, cov) for k in chosen}
        order = sorted(vals, key=vals.get)
        fig, ax = plt.subplots(figsize=(5.2, 0.55 * len(order) + 1.2))
        lo = max(0.0, min(vals.values()) - 0.05)
        for i, k in enumerate(order):   # точечная диаграмма: ось не от нуля, поэтому не столбики
            ax.hlines(i, lo, vals[k], color=COL[k], lw=2)
            ax.plot(vals[k], i, marker=MARK[k], color=COL[k], ms=9, mec=SURFACE, mew=1.5)
            ax.text(vals[k] + 0.004, i, f"{vals[k]:.3f}", va="center", fontsize=9, color=INK)
        ax.set_yticks(range(len(order)), [E.LABELS[k] for k in order])
        ax.set_xlim(lo, min(1.02, max(vals.values()) + 0.04))
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("Точность")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    st.markdown("##### Сводная таблица")
    rows = [{"Метод": E.LABELS[k], "AUROC": R.scores[k]["auroc"], "Точность @ 0,8": R.scores[k]["acc80"],
             "Точность @ 0,9": R.scores[k]["acc90"]} for k in chosen]
    st.dataframe(pd.DataFrame(rows).set_index("Метод").style.format("{:.3f}", na_rep="–").highlight_max(color="#cfe3fb"),
                 width="stretch")
    if R.conf_cov is not None:
        st.info(f"**Конформное предсказание** при α = {fmt(alpha, 2)}: реальное покрытие {fmt(R.conf_cov)} "
                f"(гарантия не ниже {fmt(1 - alpha, 2)}), в среднем {fmt(R.conf_sets.sum(1).mean(), 2)} класса в множестве ответов.")

# ---------- 3. Типы неопределённости ----------
with tabs[2]:
    if R.decomp is None:
        st.info("Для разложения включите метод «Ансамбль – эпистемическая (MI)» в боковой панели (шаг 3).")
    else:
        t, al, ep = R.decomp["total"], R.decomp["alea"], R.decomp["epi"]
        takeaway("**Что показывает:** из чего состоит сомнение модели. **Алеаторная** – шум в данных, её не убрать. "
                 "**Эпистемическая** – модель мало знает, члены ансамбля спорят; её уменьшают новыми данными.")
        a1, a2, a3 = st.columns(3)
        a1.metric("Общая, нат", f"{t.mean():.3f}", border=True)
        a2.metric("Алеаторная (шум данных)", f"{al.mean():.3f}", border=True)
        a3.metric("Эпистемическая (знания модели)", f"{ep.mean():.3f}", border=True)
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.8))
        ok = R.correct
        for ax, vals, title in [(axes[0], ep, "Эпистемическая (MI)"), (axes[1], al, "Алеаторная")]:
            b = np.linspace(0, max(vals.max(), 1e-6), 24)
            ax.hist(vals[ok], bins=b, density=True, histtype="stepfilled", color="#2a78d6", alpha=0.55,
                    label=f"верные (среднее {vals[ok].mean():.3f})")
            if (~ok).any():
                ax.hist(vals[~ok], bins=b, density=True, histtype="stepfilled", color="#eb6834", alpha=0.55,
                        label=f"ошибки (среднее {vals[~ok].mean():.3f})")
            ax.set_title(title, loc="left"); ax.set_xlabel("нат"); ax.set_ylabel("плотность")
            ax.legend(fontsize=8.5)
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)
        if (~ok).any() and ep[~ok].mean() > ep[ok].mean():
            st.success(f"На ошибочных предсказаниях эпистемическая неопределённость в "
                       f"{ep[~ok].mean() / max(ep[ok].mean(), 1e-9):.1f} раза выше, чем на верных: ошибки вызваны "
                       "в первую очередь нехваткой знаний модели.")

# ---------- 4. Разбор объекта ----------
with tabs[3]:
    takeaway("**Что показывает:** как модель оценивает один конкретный объект и стоит ли ему доверять. "
             "Нажмите кнопку или выберите номер объекта.")
    n = len(R.y_idx)
    first = chosen[0]
    if "idx" not in st.session_state or st.session_state["idx"] >= n:
        st.session_state["idx"] = 0
    b1, b2, b3, b4 = st.columns([1, 1, 1.3, 1.2])
    if b1.button("🎲 Случайный", width="stretch"):
        st.session_state["idx"] = int(np.random.default_rng().integers(n))
    if b2.button("❌ Ошибка модели", width="stretch"):
        wrong = np.flatnonzero(~R.correct)
        if len(wrong):
            st.session_state["idx"] = int(np.random.default_rng().choice(wrong))
    if b3.button("⚠️ Самый неуверенный", width="stretch", help=f"По методу «{E.LABELS[first]}»"):
        st.session_state["idx"] = int(np.argmax(R.scores[first]["u"]))
    idx = b4.number_input("Номер объекта", 0, n - 1, key="idx", label_visibility="collapsed")

    pred, true = int(R.pred[idx]), int(R.y_idx[idx])
    p = R.proba[idx]
    pct = float(np.mean([(R.scores[k]["u"] < R.scores[k]["u"][idx]).mean() for k in chosen]))
    if pct >= 0.8:
        cls, icon, head = "s-bad", "🚩", "Рекомендуется ручная проверка"
        sub = f"Этот объект сомнительнее, чем {pct * 100:.0f} % остальных."
    elif pct >= 0.5:
        cls, icon, head = "s-warn", "⚠️", "Есть сомнения"
        sub = f"Неопределённость выше, чем у {pct * 100:.0f} % объектов."
    else:
        cls, icon, head = "s-ok", "✅", "Модель уверена"
        sub = f"Этот объект увереннее, чем {(1 - pct) * 100:.0f} % остальных."
    st.markdown(f'<div class="status {cls}">{icon} {head}<small>{sub}</small></div>', unsafe_allow_html=True)

    cA, cB = st.columns([1, 2])
    with cA:
        if R.images is not None:
            fig, ax = plt.subplots(figsize=(2.8, 2.8))
            ax.imshow(R.images[idx], cmap=R.image_cmap, interpolation="nearest" if R.images.shape[1] <= 8 else "bilinear")
            ax.axis("off")
            st.pyplot(fig, width="content")
            plt.close(fig)
        else:
            names = (R.feature_names or [f"x{j}" for j in range(R.X_test.shape[1])])[:8]
            st.dataframe(pd.DataFrame({"признак": names, "значение": R.X_test[idx][:8]}).set_index("признак"),
                         width="stretch")
            st.caption("Первые 8 признаков объекта.")
        st.markdown(f"**Истинный класс:** {R.class_names[true]}")
        st.markdown(f"**Ответ модели:** {R.class_names[pred]} " + ("✅ верно" if pred == true else "❌ неверно"))
        if pred != true and pct < 0.5:
            st.warning("**Уверенная ошибка:** модель ошиблась, но методы этого не заметили.")
        elif pred != true:
            st.success("**Ошибка замечена:** такой ответ можно отправить на проверку.")
    with cB:
        st.markdown("##### Вероятности классов")
        top = np.argsort(p)[::-1][:6][::-1]
        fig, ax = plt.subplots(figsize=(5.6, 3.2))
        colors = ["#2a78d6" if c == pred else "#c3c2b7" for c in top]
        ax.barh([R.class_names[c] for c in top], p[top], color=colors, height=0.6)
        for i, c in enumerate(top):
            ax.text(p[c] + 0.01, i, f"{p[c]:.2f}" + ("  ← истина" if c == true else ""), va="center", fontsize=9)
        ax.set_xlim(0, 1.3); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.grid(axis="y", visible=False)
        ax.set_xlabel("Вероятность")
        fig.tight_layout()
        st.pyplot(fig, width="stretch")
        plt.close(fig)

    st.markdown("##### Оценки неопределённости")
    rows = []
    for k in chosen:
        u = R.scores[k]["u"]
        rows.append({"Метод": E.LABELS[k], "Оценка (0–1)": float(u[idx]),
                     "Сомнительнее, чем": f"{(u < u[idx]).mean() * 100:.0f} % объектов"})
    st.dataframe(pd.DataFrame(rows).set_index("Метод").style.format({"Оценка (0–1)": "{:.3f}"}), width="stretch")
    if R.conf_sets is not None:
        s = [R.class_names[c] for c in np.flatnonzero(R.conf_sets[idx])]
        st.markdown(f"**Конформное множество (α = {fmt(alpha, 2)}):** {{ {', '.join(s) if s else '∅'} }}")
        st.caption("Один класс в множестве – модель уверена; несколько – метод не может исключить эти классы.")

# ---------- 5. Архитектура ----------
with tabs[4]:
    takeaway("**Что показывает:** как устроен код. Все методы – наследники одного класса, поэтому подставляются "
             "друг вместо друга, а новый метод добавляется без изменения старого кода.")
    l, r = st.columns([1.2, 1])
    with l:
        if os.path.exists("assets/uml.png"):
            st.image("assets/uml.png", caption="Диаграмма классов (рисунок 1 курсовой работы)")
    with r:
        st.markdown("**Реестр фабрики (`EstimatorFactory`)**")
        st.write(", ".join(f"`{n}`" for n in EstimatorFactory.names()))
        st.markdown("**Расширяемость.** Метод «Джини» добавлен одним новым файлом и одной строкой регистрации:")
        st.code(inspect.getsource(GiniEstimator), language="python")
        st.code('EstimatorFactory.register("gini", lambda m, **c: GiniEstimator(m))', language="python", wrap_lines=True)
