"""
Логика анализа журнала действий Pilot BIM.
"""
from __future__ import annotations

import io
import uuid
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

RANDOM_STATE = 42

SERVICE_ACCOUNTS = {"bimadmin", "pilot_online_service", "Действие сервера", "Администратор сервера",
                    "sAccountSarex", "sAccountSarex_stage", "LMP_User"}
SERVICE_PREFIXES = ("horizon\\presale",)
ALIASES = {"BSM": "Bitiev_SM", "BPE": "Bashirova_PE"}

BASE_WORK_ACTIONS = ["Создание элемента", "Изменение файла",
                     "Изменение атрибутов элемента", "Изменение связи"]

CATEGORIES = {
    "Работа с содержимым": ["Создание элемента", "Изменение файла", "Изменение атрибутов элемента",
                            "Перемещение в корзину", "Безвозвратное удаление", "Восстановление из корзины"],
    "Администрирование": ["Добавление прав доступа", "Удаление прав доступа", "Изменение статуса секретности",
                          "Изменение орг.структуры", "Изменение конфигурации", "Изменение пользователей",
                          "Заморозка элемента", "Изменение состояния блокировки", "Подписка на изменения"],
    "Структура проекта": ["Изменение связи", "Перемещение элемента"],
    "Сессии (лицензии)": ["Получение лицензии", "Освобождение лицензии"],
    "Ошибки": ["Не принято сервером", "Неуспешная аутентификация"],
    "Системные": ["Удаление версий файлов"],
}
ACTION2CAT = {a: c for c, acts in CATEGORIES.items() for a in acts}

FUNC_GROUP = {"BIM-модели": "sh_models", "Проверка коллизий": "sh_checks", "Проверка инф. модели": "sh_checks",
              "Поисковые наборы": "sh_checks", "Точки обзора": "sh_checks", "Замечания к модели": "sh_remarks",
              "Замечания к документам": "sh_remarks", "Документы и файлы": "sh_docs", "Фото 360": "sh_photo"}

SEG_FEATURES = {"active_days": "Активные дни", "active_weeks": "Активные недели",
                "recency": "Дней с посл. активности", "sess_per_day": "Сессий в день",
                "med_sess": "Медиана сессии", "hours_per_day": "Часов в день",
                "work_day_share": "Доля дней с правками", "log_work_per_day": "Правок в день (log)",
                "log_objs": "Объектов (log)", "n_func": "Число функций", "sh_models": "Доля: модели",
                "sh_checks": "Доля: проверки", "sh_remarks": "Доля: замечания",
                "sh_docs": "Доля: документы", "sh_photo": "Доля: фото 360"}

SEGMENTS = ["Ключевые BIM-пользователи", "Документооборот", "Проверяющие",
            "Регулярные наблюдатели", "Эпизодические"]


# ----------------------------------------------------------------------------
# Чтение журнала
# ----------------------------------------------------------------------------
def read_journal(path) -> pd.DataFrame:
    """Устойчивое чтение выгрузки журнала (разделитель «|», 10 полей, переносы строк
    и «|» внутри «Дополнительной информации»). Принимает .csv или .zip."""
    path = Path(path)
    if path.suffix.lower() == ".zip":
        z = zipfile.ZipFile(path)
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        fh = io.TextIOWrapper(z.open(name), encoding="utf-8-sig", newline="")
    else:
        fh = open(path, encoding="utf-8-sig", newline="")
    rows, buf, cols = [], "", None
    with fh:
        for line in fh:
            line = line.rstrip("\r\n")
            if cols is None:
                cols = line.split("|")
                continue
            buf = line if not buf else buf + " " + line
            k = buf.count("|")
            if k == 9:
                rows.append(buf.split("|"))
                buf = ""
            elif k > 9:
                p = buf.split("|")
                extra = k - 9
                rows.append(p[:5] + ["|".join(p[5:6 + extra])] + p[6 + extra:])
                buf = ""
    out = pd.DataFrame(rows, columns=cols).replace("", None)
    out["ts"] = pd.to_datetime(out["Дата"], format="%d.%m.%Y %H:%M", errors="coerce")
    return out


def element_function(t):
    """Функция системы по типу элемента."""
    if not isinstance(t, str):
        return None
    if t in ("bim_modelPart", "bim_modelPartSolids", "bim_modelPart_pointCloud",
             "bim_modelPart_other3Dmodel", "bim_coordinationModel", "bim_modelPartFolder"):
        return "BIM-модели"
    if t in ("bim_clashDetectionJournal", "bim_modelIssue"):
        return "Проверка коллизий"
    if t in ("bim_modelRemark", "bim_modelRemarksFolder"):
        return "Замечания к модели"
    if t in ("bim_viewPoint", "bim_viewPointsFolder"):
        return "Точки обзора"
    if t in ("bim_searchSet", "bim_searchSetsFolder"):
        return "Поисковые наборы"
    if t.startswith("bim_informationModelCheck") or t == "bim_modelCheckerJournalsFolder":
        return "Проверка инф. модели"
    if t == "doc_photo360":
        return "Фото 360"
    if t in ("doc_remark", "doc_remarksFolder", "doc_issue"):
        return "Замечания к документам"
    if t.startswith("Report"):
        return "Отчёты"
    if t in ("File", "document", "main_set", "section", "subsection") or t.startswith("Shortcut"):
        return "Документы и файлы"
    if t in ("Project_folder", "project", "projectfolder", "bim_relationProxyFolder", "bim_relationProxy"):
        return "Структура проекта"
    if "xtension" in t:
        return "Расширения"
    return "Прочее"


# ----------------------------------------------------------------------------
# Подготовка данных
# ----------------------------------------------------------------------------
@dataclass
class Prepared:
    journal: pd.DataFrame
    work: pd.DataFrame
    sessions: pd.DataFrame
    presence: pd.DataFrame
    writers: set
    END: pd.Timestamp
    START: pd.Timestamp = None
    START: pd.Timestamp = None


def prepare(raw: pd.DataFrame) -> Prepared:
    j = raw.rename(columns={"Имя пользователя": "login", "Действие": "action", "Тип элемента": "etype",
                            "Идентификатор элемента": "eid", "Дополнительная информация": "info"})
    for c in ("login", "action", "etype", "eid", "info"):
        if c not in j:
            j[c] = None
    j = j.dropna(subset=["ts"]).copy()
    j["ts"] = pd.to_datetime(j["ts"], errors="coerce")
    j = j.dropna(subset=["ts"]).sort_values("ts", kind="mergesort").reset_index(drop=True)
    END = j.ts.max().normalize()

    login = j.login.fillna("").astype(str).str.strip()
    j["login"] = login
    j["is_service"] = login.isin(SERVICE_ACCOUNTS) | login.str.startswith(SERVICE_PREFIXES) | (login == "")
    j["user_id"] = login.str.replace(r"_stage$", "", regex=True).replace(ALIASES)
    j["category"] = j.action.map(ACTION2CAT).fillna("Прочее")
    j["func"] = j.etype.map({t: element_function(t) for t in j.etype.dropna().unique()})
    j["is_work"] = (~j.is_service) & (j.category == "Работа с содержимым") \
        & (~j.func.isin(["Структура проекта", "Расширения"]))
    work = j[j.is_work]

    # сессии по лицензиям
    lic = j[j.category == "Сессии (лицензии)"].copy()
    if lic.empty:
        sessions = pd.DataFrame(columns=["sid", "start", "user_id", "svc", "end_ts", "dur_min"])
    else:
        ext = lic["info"].astype("string").str.extract(
            r"Используется: (\d+), идентификатор продукта: (\d+), идентификатор сессии: ([\w-]+)")
        lic[["used", "product", "sid"]] = ext.values
        s_start = lic[lic.action == "Получение лицензии"].groupby("sid").agg(
            start=("ts", "min"), user_id=("user_id", "first"), svc=("is_service", "first"))
        s_end = lic[lic.action == "Освобождение лицензии"].groupby("sid").agg(end_ts=("ts", "max"))
        sessions = s_start.join(s_end, how="left").reset_index()
        sessions = sessions[~sessions.svc]
        sessions["dur_min"] = ((sessions.end_ts - sessions.start).dt.total_seconds() / 60).clip(upper=480)
        sessions = sessions.sort_values("start", kind="mergesort").reset_index(drop=True)

    return Prepared(j, work, sessions, build_presence(work, sessions), set(work.user_id), END,
                    j.ts.min().normalize())


def build_presence(work: pd.DataFrame, sessions: pd.DataFrame) -> pd.DataFrame:
    """Присутствие: вход в систему (сессия) или правка объекта."""
    presence = pd.concat([
        work[["user_id", "ts"]].assign(kind="work"),
        sessions[["user_id", "start"]].rename(columns={"start": "ts"}).assign(kind="session"),
    ], ignore_index=True)
    presence["ts"] = pd.to_datetime(presence["ts"])
    presence["day"] = presence.ts.dt.normalize()
    return presence


def filter_prepared(P: Prepared, start=None, end=None, users=None, funcs=None,
                    kind="all", seg_users=None) -> Prepared:
    """Глобальные фильтры дашборда.
    start/end — период (включительно); users — список логинов; funcs — функции системы;
    kind — all | writers (вносят правки) | observers (только заходят);
    seg_users — множество пользователей выбранных сегментов."""
    lo = pd.Timestamp(start) if start else None
    hi = pd.Timestamp(end) + pd.Timedelta(days=1) if end else None

    def tm(ts):
        m = pd.Series(True, index=ts.index)
        if lo is not None:
            m &= ts >= lo
        if hi is not None:
            m &= ts < hi
        return m

    j, w, s = P.journal[tm(P.journal.ts)], P.work[tm(P.work.ts)], P.sessions[tm(P.sessions.start)]
    allowed = set(users) if users else None
    if seg_users is not None:
        allowed = set(seg_users) if allowed is None else allowed & set(seg_users)
    if kind in ("writers", "observers"):
        writers = set(w.user_id)
        base = writers if kind == "writers" else (set(s.user_id) | writers) - writers
        allowed = base if allowed is None else allowed & base
    if allowed is not None:
        j, w, s = j[j.user_id.isin(allowed)], w[w.user_id.isin(allowed)], s[s.user_id.isin(allowed)]
    if funcs:
        w = w[w.func.isin(funcs)]
        j = j[~j.is_work | j.func.isin(funcs)]
    END = min(P.END, pd.Timestamp(end).normalize()) if end else P.END
    return Prepared(j, w, s, build_presence(w, s), set(w.user_id), END,
                    pd.Timestamp(start).normalize() if start else P.START)


# ----------------------------------------------------------------------------
# Обзор, функции, удержание
# ----------------------------------------------------------------------------
def kpis(P: Prepared) -> dict:
    last30 = P.presence[P.presence.ts >= P.END - pd.Timedelta(days=29)]
    return {
        "Записей в журнале": len(P.journal),
        "Доля сервисных записей, %": round(P.journal.is_service.mean() * 100, 1),
        "Сотрудников в системе": P.presence.user_id.nunique(),
        "Вносят изменения": len(P.writers),
        "Активных за 30 дней": last30.user_id.nunique(),
        "Правят за 30 дней": last30[last30.kind == "work"].user_id.nunique(),
    }


def mau_table(P: Prepared, months: int = 36) -> pd.DataFrame:
    pm = P.presence[P.presence.ts >= P.END - pd.DateOffset(months=months)].copy()
    pm["month"] = pm.ts.dt.to_period("M").dt.to_timestamp()
    return pd.DataFrame({
        "Все активные": pm.groupby("month").user_id.nunique(),
        "Вносят изменения": pm[pm.kind == "work"].groupby("month").user_id.nunique(),
    }).fillna(0).astype(int)


def category_counts(P: Prepared) -> pd.DataFrame:
    d = P.journal[~P.journal.is_service]
    return d.groupby(["category", "action"]).size().reset_index(name="n")


def function_heat(P: Prepared) -> pd.DataFrame:
    start12 = (P.END - pd.DateOffset(months=11)).to_period("M").to_timestamp()
    wm = P.work.assign(month=P.work.ts.dt.to_period("M").dt.to_timestamp())
    wm = wm[(wm.month >= start12) & (wm.func != "Прочее")]
    heat = wm.groupby(["func", "month"]).user_id.nunique().unstack(fill_value=0)
    if heat.empty:
        return heat
    heat.columns = [m.strftime("%Y-%m") for m in heat.columns]
    return heat.loc[heat.sum(1).sort_values(ascending=False).index]


def function_reach(P: Prepared, days: int = 90) -> pd.Series:
    w = P.work[(P.work.ts >= P.END - pd.Timedelta(days=days - 1)) & (P.work.func != "Прочее")]
    if w.empty:
        return pd.Series(dtype=float)
    return (w.groupby("func").user_id.nunique() / w.user_id.nunique() * 100).round(0) \
        .sort_values(ascending=False)


def kaplan_meier(T, E):
    T, E = np.asarray(T), np.asarray(E)
    t_out, s_out, s = [0], [100.0], 1.0
    for t in np.sort(np.unique(T[E == 1])):
        s *= 1 - ((T == t) & (E == 1)).sum() / (T >= t).sum()
        t_out.append(t)
        s_out.append(s * 100)
    t_out.append(T.max())
    s_out.append(s * 100)
    return np.array(t_out), np.array(s_out)


def retention(P: Prepared, churn_gap: int = 60):
    """Возвращает (кривые Каплана–Мейера, матрица когорт)."""
    life = P.presence.groupby("user_id").agg(first=("ts", "min"), last=("ts", "max"))
    life = life[life["first"] >= P.END - pd.DateOffset(years=3)]
    life["T"] = (life["last"] - life["first"]).dt.days
    life["E"] = ((P.END - life["last"]).dt.days > churn_gap).astype(int)
    life["group"] = np.where(life.index.isin(P.writers), "Вносят правки", "Только заходят")
    curves = {}
    for g in ["Вносят правки", "Только заходят"]:
        d = life[life.group == g]
        if len(d) >= 2:
            t, s = kaplan_meier(d["T"], d["E"])
            curves[g] = {"t": t, "s": s, "n": len(d)}

    pq = P.presence.assign(q=P.presence.ts.dt.to_period("Q"))
    pq["cohort"] = pq.user_id.map(pq.groupby("user_id").q.min())
    pq = pq[pq.cohort >= P.END.to_period("Q") - 8]
    pq["age"] = (pq.q - pq.cohort).apply(lambda x: x.n)
    size = pq.groupby("cohort").user_id.nunique()
    ret = pq.groupby(["cohort", "age"]).user_id.nunique().unstack().div(size, axis=0) * 100
    last_q = P.END.to_period("Q")
    max_q = last_q if P.END >= last_q.end_time.normalize() - pd.Timedelta(days=1) else last_q - 1
    for c in ret.index:
        ret.loc[c, [a for a in ret.columns if c + a > max_q]] = np.nan
    ret = ret[(size.reindex(ret.index) >= 5) & (ret.index <= max_q)].dropna(axis=1, how="all")
    ret.index = [f"{c} (n={size[c]})" for c in ret.index]
    ret.columns = [f"+{a}" for a in ret.columns]
    return curves, ret


# ----------------------------------------------------------------------------
# Базовая кластеризация
# ----------------------------------------------------------------------------
BASE_NAMES = {1: "Регулярные", 2: "Периодические", 3: "Эпизодические"}
BASE_COLS = ["active_days", "active_weeks", "events_per_active_day", "unique_objects", "unique_actions",
             "model_part_share", "recency_days", "creation_share", "file_change_share",
             "attribute_change_share"]


def base_clusters(P: Prepared, lookback=90, min_days=2, k=3):
    """Кластеризация пользователей по рабочим действиям. Возвращает dict или {'error': str}."""
    df = P.journal[(~P.journal.is_service) & P.journal.action.isin(BASE_WORK_ACTIONS)].copy()
    if df.empty:
        return {"error": "Нет рабочих событий."}
    end = df.ts.max().normalize()
    start = end - pd.Timedelta(days=lookback - 1)
    df = df[df.ts.between(start, end + pd.Timedelta(days=1), inclusive="left")]
    df["day"] = df.ts.dt.normalize()
    df["week"] = df.ts.dt.to_period("W").astype(str)
    df["is_model"] = df.etype.astype(str).eq("bim_modelPart").astype(int)

    g = df.groupby("user_id")
    f = g.agg(total_events=("action", "size"), active_days=("day", "nunique"),
              active_weeks=("week", "nunique"), unique_actions=("action", "nunique"),
              unique_objects=("eid", "nunique"), model_part_share=("is_model", "mean"),
              last_active=("day", "max"))
    f["events_per_active_day"] = f.total_events / f.active_days
    f["recency_days"] = (end - f.last_active).dt.days
    for act, name in [("Создание элемента", "creation_share"), ("Изменение файла", "file_change_share"),
                      ("Изменение атрибутов элемента", "attribute_change_share"),
                      ("Изменение связи", "link_change_share")]:
        f[name] = df.action.eq(act).groupby(df.user_id).mean()
    f = f[f.active_days >= min_days].copy()
    if len(f) < max(6, k + 1):
        return {"error": f"Для кластеризации недостаточно пользователей: {len(f)} "
                         f"(нужно ≥ {max(6, k + 1)}). Увеличьте период или снизьте порог."}

    X = f[BASE_COLS].copy()
    for c in ["events_per_active_day", "unique_objects"]:
        X[c] = np.log1p(X[c].clip(lower=0))
    X = pd.DataFrame(SimpleImputer(strategy="median").fit_transform(X), index=X.index, columns=X.columns)
    X = X.loc[:, X.nunique() > 1]
    Z = StandardScaler().fit_transform(X)
    km = KMeans(n_clusters=k, n_init=20, random_state=RANDOM_STATE).fit(Z)
    f["cluster"] = km.labels_ + 1
    sil = silhouette_score(Z, km.labels_) if len(set(km.labels_)) > 1 else float("nan")

    summary = f.groupby("cluster")[BASE_COLS + ["total_events"]].median().round(2)
    summary.insert(0, "users", f.groupby("cluster").size())
    summary["user_share_pct"] = (100 * summary.users / len(f)).round(1)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    xy = pca.fit_transform(Z)
    f["pc1"], f["pc2"] = xy[:, 0], xy[:, 1]
    profile = pd.DataFrame(Z, index=f.index, columns=X.columns).assign(cluster=f.cluster).groupby("cluster").mean()
    return {"features": f, "summary": summary, "silhouette": sil, "profile": profile,
            "period": (start.date(), end.date())}


# ----------------------------------------------------------------------------
# Расширенная сегментация
# ----------------------------------------------------------------------------
def compare_methods(Zm, k_range=range(2, 7)) -> pd.DataFrame:
    rows = []
    for k in k_range:
        if k >= len(Zm):
            break
        rows.append({
            "k": k,
            "k-means": silhouette_score(Zm, KMeans(k, n_init=10, random_state=RANDOM_STATE).fit_predict(Zm)),
            "GMM": silhouette_score(Zm, GaussianMixture(k, covariance_type="diag", n_init=3,
                                                        random_state=RANDOM_STATE).fit(Zm).predict(Zm)),
            "Ward": silhouette_score(Zm, AgglomerativeClustering(k, linkage="ward").fit_predict(Zm)),
        })
    return pd.DataFrame(rows).set_index("k")


def extended_segments(P: Prepared, window=180, min_days=2):
    END = P.END
    start = END - pd.Timedelta(days=window - 1)
    pp = P.presence[P.presence.ts >= start].copy()
    pp["week"] = pp.ts.dt.to_period("W")
    seg = pp.groupby("user_id").agg(active_days=("day", "nunique"), active_weeks=("week", "nunique"),
                                    last=("ts", "max"))
    seg["recency"] = (END - seg["last"].dt.normalize()).dt.days

    s6 = P.sessions[P.sessions.start >= start]
    seg = seg.join(s6.groupby("user_id").agg(sessions=("dur_min", "size"), med_sess=("dur_min", "median"),
                                             hours=("dur_min", "sum")))
    w6 = P.work[P.work.ts >= start]
    seg = seg.join(w6.groupby("user_id").agg(
        work_events=("ts", "size"), work_days=("ts", lambda x: x.dt.normalize().nunique()),
        n_func=("func", "nunique"), objs=("eid", "nunique")))
    if len(w6):
        seg = seg.join(pd.crosstab(w6.user_id, w6.func.map(FUNC_GROUP).fillna("other"), normalize="index"))
    for c in ["sh_models", "sh_checks", "sh_remarks", "sh_docs", "sh_photo"]:
        if c not in seg:
            seg[c] = 0.0
    num = [c for c in seg.columns if c != "last"]
    seg[num] = seg[num].fillna(0)
    seg = seg[seg.active_days >= min_days].copy()
    if len(seg) < 12:
        return {"error": f"В окне {window} дн. только {len(seg)} пользователей — для 4 сегментов мало."}

    seg["sess_per_day"] = seg.sessions / seg.active_days
    seg["hours_per_day"] = seg.hours / 60 / seg.active_days
    seg["work_day_share"] = seg.work_days / seg.active_days
    seg["log_work_per_day"] = np.log1p(seg.work_events / seg.active_days)
    seg["log_objs"] = np.log1p(seg.objs)

    Z = StandardScaler().fit_transform(seg[list(SEG_FEATURES)])
    labels = KMeans(4, n_init=20, random_state=RANDOM_STATE).fit_predict(Z)
    seg["c4"] = labels
    med = seg.groupby("c4")[list(SEG_FEATURES)].median()

    # названия по профилю, а не по номеру кластера
    names = {med.work_day_share.idxmin(): "obs"}
    names[med.drop(index=list(names)).sh_checks.idxmax()] = "Проверяющие"
    rest = [c for c in med.index if c not in names]
    key = max(rest, key=lambda c: med.loc[c, "n_func"])
    names[key] = "Ключевые BIM-пользователи"
    names.update({c: "Документооборот" for c in rest if c != key})
    seg["segment"] = seg.c4.map(names)

    obs = seg[seg.segment == "obs"]
    if len(obs) >= 4:
        obs_f = ["active_days", "active_weeks", "recency", "hours_per_day"]
        sub = KMeans(2, n_init=20, random_state=RANDOM_STATE).fit_predict(
            StandardScaler().fit_transform(obs[obs_f]))
        regular = obs.assign(l=sub).groupby("l").active_days.median().idxmax()
        seg.loc[obs.index, "segment"] = np.where(sub == regular, "Регулярные наблюдатели", "Эпизодические")
    else:
        seg.loc[obs.index, "segment"] = "Эпизодические"

    summary = seg.groupby("segment").agg(**{
        "Пользователей": ("active_days", "size"), "Акт. дней (медиана)": ("active_days", "median"),
        "Часов в день": ("hours_per_day", "median"), "Дней с посл. визита": ("recency", "median"),
        "Правок": ("work_events", "median"), "Функций": ("n_func", "median")}).reindex(SEGMENTS).dropna(how="all")
    summary["Доля, %"] = (summary["Пользователей"] / len(seg) * 100).round(0)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    xy = pca.fit_transform(Z)
    seg["pc1"], seg["pc2"] = xy[:, 0], xy[:, 1]
    profile = pd.DataFrame(Z, index=seg.index, columns=list(SEG_FEATURES.values())) \
        .assign(s=seg.segment).groupby("s").mean().reindex(SEGMENTS).dropna(how="all")
    return {"seg": seg, "summary": summary.round(1), "profile": profile,
            "silhouette": silhouette_score(Z, labels), "explained": pca.explained_variance_ratio_ * 100,
            "compare": compare_methods(Z)}


# ----------------------------------------------------------------------------
# Сеть совместной работы
# ----------------------------------------------------------------------------
def collaboration_network(P: Prepared, seg_df: pd.DataFrame | None, window=365, min_shared=3):
    wn = P.work[(P.work.ts >= P.END - pd.Timedelta(days=window - 1)) & P.work.eid.notna()]
    pair = {}
    for us in wn.groupby("eid").user_id.unique():
        us = sorted(us)
        if 2 <= len(us) <= 15:
            for i in range(len(us)):
                for j in range(i + 1, len(us)):
                    pair[(us[i], us[j])] = pair.get((us[i], us[j]), 0) + 1
    G = nx.Graph()
    G.add_weighted_edges_from([(a, b, w) for (a, b), w in pair.items() if w >= min_shared])
    if G.number_of_nodes() < 2:
        return {"error": "Нет связей при выбранном пороге общих объектов."}
    comms = nx.community.louvain_communities(G, weight="weight", seed=RANDOM_STATE)
    mod = nx.community.modularity(G, comms, weight="weight")
    volume = wn.user_id.value_counts()
    pos = nx.spring_layout(G, k=1.2 / np.sqrt(len(G)), seed=RANDOM_STATE, iterations=300, weight=None)
    seg_map = seg_df.segment.to_dict() if seg_df is not None else {}
    nodes = pd.DataFrame({
        "user": list(G.nodes), "x": [pos[n][0] for n in G.nodes], "y": [pos[n][1] for n in G.nodes],
        "edits": [int(volume.get(n, 0)) for n in G.nodes],
        "segment": [seg_map.get(n, "Нет в сегментации") for n in G.nodes],
        "degree": [G.degree(n, weight="weight") for n in G.nodes]})
    edges = [(pos[a], pos[b], d["weight"]) for a, b, d in G.edges(data=True)]
    return {"nodes": nodes, "edges": edges, "modularity": mod, "n_comm": len(comms),
            "n_edges": G.number_of_edges(), "n_writers": wn.user_id.nunique()}


# ----------------------------------------------------------------------------
# Метрики для владельца продукта: кто, чем и как часто пользуется
# ----------------------------------------------------------------------------
CHURN_GAP = 60      # дней без активности = ушёл
COOLING_GAP = 14    # дней без активности = начал остывать


def stickiness(P: Prepared, days: int = 30) -> dict:
    """DAU/MAU: средний дневной охват (по будням) относительно месячного."""
    pr = P.presence[P.presence.ts >= P.END - pd.Timedelta(days=days - 1)]
    if pr.empty:
        return {}
    daily = pr.groupby("day").user_id.nunique()
    daily = daily[daily.index.dayofweek < 5]
    mau = pr.user_id.nunique()
    dau = float(daily.mean()) if len(daily) else 0.0
    return {"dau": dau, "mau": mau, "ratio": dau / mau if mau else 0.0}


def user_table(P: Prepared, seg_series: pd.Series | None = None, days: int = 90) -> pd.DataFrame:
    """Одна строка на пользователя: сегмент, статус, частота, основная функция."""
    END, start = P.END, P.END - pd.Timedelta(days=days - 1)
    pr = P.presence
    t = pr.groupby("user_id").agg(first=("ts", "min"), last=("ts", "max"))
    t = t.join(pr[pr.ts >= start].groupby("user_id").agg(active_days=("day", "nunique")))
    w = P.work[(P.work.ts >= start) & (P.work.func != "Прочее")]
    t = t.join(w.groupby("user_id").agg(edits=("ts", "size"), n_func=("func", "nunique")))
    if len(w):
        top = (w.groupby(["user_id", "func"]).size().reset_index(name="n")
               .sort_values("n", ascending=False).drop_duplicates("user_id").set_index("user_id"))
        t["top_func"] = top["func"]
        t["top_share"] = top["n"] / w.groupby("user_id").size() * 100
    else:
        t["top_func"], t["top_share"] = None, np.nan
    t[["active_days", "edits", "n_func"]] = t[["active_days", "edits", "n_func"]].fillna(0)
    t["recency"] = (END - t["last"].dt.normalize()).dt.days
    t["per_week"] = t.active_days / (days / 7)
    t["status"] = np.select([t.recency <= COOLING_GAP, t.recency <= CHURN_GAP], ["Активен", "Остывает"], "Ушёл")
    t["segment"] = seg_series.reindex(t.index) if seg_series is not None else np.nan
    t["segment"] = t["segment"].fillna("—")
    t["top_func"] = t["top_func"].fillna("—")
    return t.sort_values("recency")


def segment_function_reach(P: Prepared, seg_series: pd.Series | None, days: int = 90) -> pd.DataFrame:
    """% пользователей сегмента, правивших объекты функции за период."""
    if seg_series is None:
        return pd.DataFrame()
    present = set(P.presence.user_id)
    segs = seg_series[seg_series.index.isin(present)]
    w = P.work[(P.work.ts >= P.END - pd.Timedelta(days=days - 1)) & (P.work.func != "Прочее")]
    rows = {}
    for s in SEGMENTS:
        us = set(segs[segs == s].index)
        if us:
            rows[s] = w[w.user_id.isin(us)].groupby("func").user_id.nunique() / len(us) * 100
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).T.fillna(0)
    return df[df.sum().sort_values(ascending=False).index] if df.shape[1] else df


def user_function_profile(P: Prepared, top_n: int = 30, days: int = 90) -> pd.DataFrame:
    """Доля правок пользователя по функциям (%), топ-N по числу правок."""
    w = P.work[(P.work.ts >= P.END - pd.Timedelta(days=days - 1)) & (P.work.func != "Прочее")]
    if w.empty:
        return pd.DataFrame()
    m = pd.crosstab(w.user_id, w.func)
    m = m.loc[m.sum(1).sort_values(ascending=False).index[:top_n]]
    return m.div(m.sum(1), axis=0) * 100


# ----------------------------------------------------------------------------
# Демо-данные (чтобы дашборд запускался без реальной выгрузки)
# ----------------------------------------------------------------------------
def make_demo_journal(seed=7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    end = pd.Timestamp("2026-10-28")
    # тип: (число людей, доля активных дней, правок/день, типы элементов, длит. сессии мин)
    profiles = {
        "key":   (9, 0.45, 60, ["bim_modelPart", "bim_modelRemark", "bim_viewPoint", "bim_clashDetectionJournal", "File"], 120),
        "docs":  (16, 0.30, 15, ["File", "document", "Report_main", "doc_remark", "section"], 90),
        "check": (10, 0.25, 12, ["bim_clashDetectionJournal", "bim_informationModelCheck", "bim_searchSet", "bim_viewPoint"], 70),
        "obs_r": (20, 0.20, 0, [], 40),
        "obs_e": (25, 0.03, 0, [], 15),
    }
    work_actions = ["Создание элемента", "Изменение файла", "Изменение атрибутов элемента",
                    "Изменение связи", "Перемещение в корзину"]
    pools = {t: [f"{t[:4]}-{i}" for i in range(300)] for p in profiles.values() for t in p[3]}
    rows = []
    uid = 0
    for ptype, (n_users, p_active, per_day, etypes, sess_len) in profiles.items():
        for _ in range(n_users):
            uid += 1
            login = f"user_{uid:03d}"
            first = end - pd.Timedelta(days=int(rng.integers(20, 900)))
            days = pd.date_range(first, end, freq="D")
            days = days[(days.dayofweek < 5) & (rng.random(len(days)) < p_active)]
            if ptype == "obs_e":
                days = days[days < end - pd.Timedelta(days=int(rng.integers(0, 120)))]
            for d in days:
                t0 = d + pd.Timedelta(hours=int(rng.integers(8, 17)), minutes=int(rng.integers(0, 60)))
                sid = str(uuid.UUID(int=int(rng.integers(0, 2**62))))
                dur = max(2, rng.lognormal(np.log(sess_len), 0.5))
                info = f"Используется: {int(rng.integers(1, 30))}, идентификатор продукта: 1, идентификатор сессии: {sid}"
                rows.append((t0, login, "Получение лицензии", None, None, info))
                rows.append((t0 + pd.Timedelta(minutes=dur), login, "Освобождение лицензии", None, None, info))
                if per_day:
                    for _ in range(max(1, int(rng.poisson(per_day)))):
                        et = rng.choice(etypes)
                        rows.append((t0 + pd.Timedelta(minutes=float(rng.uniform(0, dur))), login,
                                     rng.choice(work_actions, p=[.25, .35, .3, .05, .05]), et,
                                     str(rng.choice(pools[et])), None))
    for _ in range(3000):  # сервисные учётки
        rows.append((end - pd.Timedelta(minutes=float(rng.uniform(0, 60 * 24 * 300))), "bimadmin",
                     "Изменение файла", "File", "svc-1", None))
    df = pd.DataFrame(rows, columns=["ts", "Имя пользователя", "Действие", "Тип элемента",
                                     "Идентификатор элемента", "Дополнительная информация"])
    df["ts"] = df.ts.dt.floor("min")
    df["Дата"] = df.ts.dt.strftime("%d.%m.%Y %H:%M")
    return df.sort_values("ts").reset_index(drop=True)


# ============================================================================
# Слой для владельца продукта: фильтры, динамика, частота, зона риска, выводы
# ============================================================================
NO_SEG = "Нет в сегментации"
ROLE_OPTIONS = {"all": "Все", "writers": "Вносят изменения", "viewers": "Только заходят"}
FREQ_ORDER = ["Почти каждый день (≥50% раб. дней)", "Несколько раз в неделю (20–50%)",
              "Несколько раз в месяц (5–20%)", "Эпизодически (<5%)"]
DAY = pd.Timedelta(days=1)

GLOSSARY = [
    ("Активный пользователь", "Сотрудник, который за период вошёл в систему (получил лицензию) или изменил объект. "
     "Сервисные учётки (bimadmin, pilot_online_service и т.п.) исключены, дубли учёток объединены."),
    ("Вносит изменения", "Пользователь с «рабочим» действием: создание, изменение файла или атрибутов, удаление/восстановление. "
     "Изменения структуры проекта (папки, связи) активностью не считаются."),
    ("Только заходит", "Есть сессии (получение лицензии), но нет рабочих действий. Это потребители информации: смотрят модели и документы."),
    ("Функция системы", "Определяется по типу объекта, с которым выполнялась правка (BIM-модели, коллизии, замечания, документы и т.д.). "
     "Просмотр без правок в функциях не виден: журнал фиксирует только входы."),
    ("Охват функции", "Доля пользователей, вносящих изменения, которые работали с функцией за период."),
    ("Частота использования", "Активные дни пользователя / рабочие дни периода. Почти каждый день ≥50%, несколько раз в неделю 20–50%, "
     "несколько раз в месяц 5–20%, эпизодически <5%."),
    ("DAU/MAU (липкость)", "Среднее число уникальных пользователей в рабочий день / уникальные пользователи за 30 дней. "
     "Чем выше, тем чаще люди возвращаются."),
    ("Предыдущий период", "Период такой же длины, заканчивающийся прямо перед выбранным. Δ в карточках считается к нему."),
    ("Сегмент", "Группа пользователей со схожим поведением (k-means, 4 кластера + деление наблюдателей). Считается по последним 180 дням "
     "и не зависит от фильтра периода. Это поведенческая группа, а не должность."),
    ("Силуэт", "Мера чёткости кластеров: <0,25 слабая структура, 0,25–0,5 умеренная, >0,5 хорошая. При слабой структуре сегменты предварительные."),
    ("Зона риска", "Пользователи, которые были регулярно активны (≥5 дней) в предыдущие 90 дней, но не появлялись последние 30 дней."),
    ("Каплан–Мейер", "Доля пользователей, ещё не «ушедших» через N дней после первой активности. Уход = заданное число дней без активности; "
     "недавно активные считаются цензурированными (ещё не ушли)."),
    ("Когорта", "Пользователи, впервые появившиеся в одном квартале; показано, какая доля из них активна в следующих кварталах."),
    ("Модулярность сети", "≈0 — рабочих групп нет, >0,3 — группы выражены. Связь между людьми = общие изменённые объекты."),
]


def filter_data(P: Prepared, start=None, end=None, funcs=(), users=(), segs=(), role="all", seg_map=None) -> Prepared:
    """Возвращает Prepared, ограниченный фильтрами. При фильтре по функции активностью считаются только
    правки в этих функциях (сессии лицензий к функциям не привязать)."""
    s = pd.Timestamp(start).normalize() if start is not None else P.START
    e = (pd.Timestamp(end).normalize() if end is not None else P.END) + DAY

    # Таблицы отсортированы по времени в prepare(). Вместо полного boolean-scan
    # миллионов строк используем бинарный поиск границ диапазона.
    def time_slice(df: pd.DataFrame, column: str, lo: pd.Timestamp, hi: pd.Timestamp):
        if df.empty:
            return df
        values = df[column]
        left = int(values.searchsorted(lo, side="left"))
        right = int(values.searchsorted(hi, side="left"))
        return df.iloc[left:right]

    j = time_slice(P.journal, "ts", s, e)
    work = time_slice(P.work, "ts", s, e)
    sess = time_slice(P.sessions, "start", s, e)

    allowed = None
    def narrow(a, b):
        return set(b) if a is None else a & set(b)
    if users:
        allowed = narrow(allowed, users)
    if segs:
        seg_map = seg_map or {}
        ids = {u for u, sg in seg_map.items() if sg in segs}
        if NO_SEG in segs:
            # Не сканируем многомиллионную presence: список пользователей
            # восстанавливается из уже подготовленных множеств.
            all_users = set(P.writers) | set(P.sessions.user_id.unique())
            ids |= all_users - set(seg_map)
        allowed = narrow(allowed, ids)
    if role != "all":
        w = set(work.user_id)
        everyone = w | set(sess.user_id)
        allowed = narrow(allowed, w if role == "writers" else everyone - w)
    if allowed is not None:
        j, work = j[j.user_id.isin(allowed)], work[work.user_id.isin(allowed)]
        sess = sess[sess.user_id.isin(allowed)]
    if funcs:
        work, j = work[work.func.isin(funcs)], j[j.func.isin(funcs)]
        sess = sess.iloc[0:0]

    presence = pd.concat([work[["user_id", "ts"]].assign(kind="work"),
                          sess[["user_id", "start"]].rename(columns={"start": "ts"}).assign(kind="session")],
                         ignore_index=True)
    presence["ts"] = pd.to_datetime(presence["ts"])
    presence["day"] = presence.ts.dt.normalize()
    return Prepared(j, work, sess, presence, set(work.user_id), e - DAY, s)


def period_metrics(P: Prepared) -> dict:
    pr = P.presence
    last30 = pr[pr.ts >= P.END - pd.Timedelta(days=29)]
    wd = last30[last30.day.dt.dayofweek < 5]
    dau = wd.groupby("day").user_id.nunique().mean() if len(wd) else 0
    mau = last30.user_id.nunique()
    days = pr.groupby("user_id").day.nunique()
    hours = pd.to_numeric(P.sessions.dur_min, errors="coerce").sum() / 60 if len(P.sessions) else 0
    return {
        "Активных пользователей": pr.user_id.nunique(),
        "Вносят изменения": len(P.writers),
        "Правок": len(P.work),
        "Правок на пользователя": round(len(P.work) / len(P.writers), 0) if P.writers else 0,
        "Сессий": len(P.sessions),
        "Часов в системе": round(hours),
        "Медиана активных дней": float(days.median()) if len(days) else 0.0,
        "Липкость DAU/MAU, %": round(dau / mau * 100, 1) if mau else 0.0,
    }


def _adoption_agg(P: Prepared) -> pd.DataFrame:
    w = P.work[P.work.func.notna()]
    if w.empty:
        return pd.DataFrame(columns=["users", "events", "med_days"], dtype=float)
    g = w.groupby("func")
    days = w.assign(day=w.ts.dt.normalize()).groupby(["func", "user_id"]).day.nunique().groupby("func").median()
    return pd.DataFrame({"users": g.user_id.nunique(), "events": g.size(), "med_days": days})


def function_adoption(cur: Prepared, prev: Prepared) -> pd.DataFrame:
    c, p = _adoption_agg(cur), _adoption_agg(prev)
    out = c.copy()
    out["share_pct"] = (out.users / max(len(cur.writers), 1) * 100).round(1)
    out["events_per_user"] = (out.events / out.users).round(0)
    out["users_prev"] = p.users.reindex(out.index).fillna(0).astype(int)
    out["delta_pct"] = np.where(out.users_prev > 0, (out.users - out.users_prev) / out.users_prev.replace(0, np.nan) * 100, np.nan)
    out = out[["users", "share_pct", "events", "events_per_user", "med_days", "users_prev", "delta_pct"]]
    out.index.name = "Функция"
    return out.sort_values("users", ascending=False)


def user_function_matrix(cur: Prepared, top=30) -> pd.DataFrame:
    w = cur.work[cur.work.func.notna()]
    if w.empty:
        return pd.DataFrame()
    m = w.pivot_table(index="user_id", columns="func", values="ts", aggfunc="count", fill_value=0)
    m = m.loc[m.sum(1).sort_values(ascending=False).head(top).index]
    return m[m.sum().sort_values(ascending=False).index]


def segment_function_share(cur: Prepared, seg_map: dict) -> pd.DataFrame:
    w = cur.work[cur.work.func.notna()]
    if w.empty:
        return pd.DataFrame()
    w = w.assign(segment=w.user_id.map(seg_map).fillna(NO_SEG))
    n = w.groupby("segment").user_id.nunique()
    x = w.groupby(["segment", "func"]).user_id.nunique().unstack(fill_value=0).div(n, axis=0) * 100
    order = [s for s in SEGMENTS + [NO_SEG] if s in x.index]
    return x.loc[order]


def user_frequency(cur: Prepared, seg_map: dict) -> pd.DataFrame:
    pr = cur.presence
    cols = ["active_days", "active_weeks", "share", "freq", "segment", "role", "events", "sessions"]
    if pr.empty:
        return pd.DataFrame(columns=cols)
    wd = max(int(np.busday_count(cur.START.date(), (cur.END + DAY).date())), 1)
    d = pr.groupby("user_id").agg(active_days=("day", "nunique"))
    d["active_weeks"] = pr.assign(w=pr.ts.dt.to_period("W")).groupby("user_id").w.nunique()
    d["share"] = (d.active_days / wd).clip(upper=1)
    d["freq"] = pd.cut(d.share, bins=[-1, .05, .2, .5, 10], labels=FREQ_ORDER[::-1]).astype(str)
    d["segment"] = pd.Series(d.index, index=d.index).map(seg_map).fillna(NO_SEG)
    d["role"] = np.where(d.index.isin(cur.writers), "Вносят изменения", "Только заходят")
    d["events"] = cur.work.groupby("user_id").size().reindex(d.index).fillna(0).astype(int)
    d["sessions"] = cur.sessions.groupby("user_id").size().reindex(d.index).fillna(0).astype(int) if len(cur.sessions) else 0
    d.index.name = "Пользователь"
    return d


def weekday_hour(cur: Prepared) -> pd.DataFrame:
    pr = cur.presence
    if pr.empty:
        return pd.DataFrame()
    h = pr.assign(wd=pr.ts.dt.dayofweek, hr=pr.ts.dt.hour).groupby(["wd", "hr"]).size().unstack(fill_value=0)
    h = h.reindex(index=range(7), columns=range(24), fill_value=0)
    h.index = ["Пн", "Вт", "Ср", "Чт", "Пт", "Сб", "Вс"]
    return h


def new_users_by_month(P: Prepared, cur: Prepared) -> pd.Series:
    first = P.presence.groupby("user_id").ts.min()
    f = first[first.index.isin(set(cur.presence.user_id))]
    f = f[(f >= cur.START) & (f < cur.END + DAY)]
    if f.empty:
        return pd.Series(dtype=int)
    return f.dt.to_period("M").dt.to_timestamp().value_counts().sort_index()


def at_risk(cur: Prepared, recent=30, before=90, min_days=5) -> pd.DataFrame:
    pr, end = cur.presence, cur.END
    recent_users = set(pr[pr.ts >= end - pd.Timedelta(days=recent - 1)].user_id)
    prior = pr[(pr.ts < end - pd.Timedelta(days=recent - 1)) & (pr.ts >= end - pd.Timedelta(days=recent + before - 1))]
    if prior.empty:
        return pd.DataFrame(columns=["Активных дней (пред. 90)", "Последняя активность", "Дней без активности", "Тип"])
    d = prior.groupby("user_id").agg(days=("day", "nunique"), last=("ts", "max"))
    d = d[(d.days >= min_days) & (~d.index.isin(recent_users))].copy()
    d["since"] = (end - d["last"].dt.normalize()).dt.days
    d["role"] = np.where(d.index.isin(cur.writers) | d.index.isin(set(cur.work.user_id)), "Вносит изменения", "Только заходит")
    d["last"] = d["last"].dt.strftime("%d.%m.%Y")
    d = d.rename(columns={"days": "Активных дней (пред. 90)", "last": "Последняя активность",
                          "since": "Дней без активности", "role": "Тип"})
    d.index.name = "Пользователь"
    return d.sort_values("Активных дней (пред. 90)", ascending=False)


def user_card(P: Prepared, cur: Prepared, user: str) -> dict:
    pr = cur.presence[cur.presence.user_id == user]
    w = cur.work[cur.work.user_id == user]
    s = cur.sessions[cur.sessions.user_id == user] if len(cur.sessions) else cur.sessions
    allp = P.presence[P.presence.user_id == user]
    monthly = pr.groupby(pr.ts.dt.to_period("M").dt.to_timestamp()).day.nunique()
    return {
        "monthly": monthly, "func": w.func.value_counts(), "action": w.action.value_counts(),
        "kpi": {"Первая активность": allp.ts.min().strftime("%d.%m.%Y") if len(allp) else "—",
                "Последняя активность": allp.ts.max().strftime("%d.%m.%Y") if len(allp) else "—",
                "Активных дней в периоде": int(pr.day.nunique()), "Правок": len(w), "Сессий": len(s),
                "Медиана сессии, мин": round(float(pd.to_numeric(s.dur_min, errors="coerce").median()), 0) if len(s) else 0,
                "Объектов": int(w.eid.nunique())}}


def findings(cur, prev, adoption, freq, risk, seg_res=None):
    """Автоматические выводы. Возвращает список (уровень, текст): info / good / warn."""
    m, pm = period_metrics(cur), period_metrics(prev)
    a, pa = m["Активных пользователей"], pm["Активных пользователей"]
    if a == 0:
        return [("warn", "За выбранный период и при выбранных фильтрах данных нет.")]
    out = []
    w = len(cur.writers)
    t = (f"Активных пользователей — {a}; {w} из них ({w / a:.0%}) вносят изменения, "
         f"остальные {a - w} только заходят в систему.")
    if pa:
        d = (a - pa) / pa
        t += f" К предыдущему периоду такой же длины: {d:+.0%} ({pa} → {a})."
        out.append(("good" if d > 0.05 else "warn" if d < -0.05 else "info", t))
    else:
        out.append(("info", t))
    if not adoption.empty:
        top = adoption.iloc[0]
        out.append(("info", f"Самая востребованная функция — «{top.name}»: {int(top.users)} пользователей "
                            f"({top.share_pct:.0f}% вносящих изменения), в среднем {int(top.events_per_user)} правок на человека."))
        dr = adoption[(adoption.users_prev >= 5) & (adoption.delta_pct <= -20)]
        if len(dr):
            out.append(("warn", "Охват заметно упал (≥20% к предыдущему периоду): " + "; ".join(
                f"«{i}» {int(r.users_prev)}→{int(r.users)}" for i, r in dr.iterrows()) + ". Стоит выяснить причину: сезонность, смена процесса или проблема с функцией."))
        gr = adoption[(adoption.users_prev >= 5) & (adoption.delta_pct >= 20)]
        if len(gr):
            out.append(("good", "Охват заметно вырос (≥20%): " + "; ".join(
                f"«{i}» {int(r.users_prev)}→{int(r.users)}" for i, r in gr.iterrows()) + "."))
        rare = adoption[adoption.share_pct < 10]
        if len(rare):
            out.append(("info", "Функции с охватом менее 10% вносящих изменения: " + ", ".join(f"«{i}»" for i in rare.index) +
                        ". Кандидаты на обучение, продвижение или пересмотр ценности."))
    if len(cur.work) and w >= 10:
        ev = cur.work.groupby("user_id").size().sort_values(ascending=False)
        k = max(1, int(round(len(ev) * 0.1)))
        out.append(("info", f"Концентрация: топ-10% пользователей ({k} чел.) делают {ev.head(k).sum() / ev.sum():.0%} всех правок."))
    if len(freq):
        daily = (freq.freq == FREQ_ORDER[0]).mean()
        rarely = (freq.freq == FREQ_ORDER[3]).mean()
        out.append(("info", f"По частоте: {daily:.0%} пользователей работают почти каждый день, {rarely:.0%} — эпизодически."))
    out.append(("info", f"Липкость DAU/MAU за последние 30 дней периода — {m['Липкость DAU/MAU, %']}%."))
    if len(risk):
        out.append(("warn", f"В зоне риска {len(risk)} пользователей: были регулярно активны, но не появлялись последние 30 дней "
                            f"(список — в Анализе → Жизненный цикл). Имеет смысл связаться с ними и выяснить причины."))
    if seg_res and "silhouette" in seg_res:
        s = seg_res["silhouette"]
        out.append(("info" if s >= 0.25 else "warn",
                    f"Качество сегментации: силуэт {s:.2f} — " + ("структура выражена." if s >= 0.5 else
                    "структура умеренная." if s >= 0.25 else "границы сегментов размыты, выводы предварительные.")))
    return out
