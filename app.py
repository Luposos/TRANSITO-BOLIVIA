from pathlib import Path
import unicodedata
import re

import altair as alt
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Tránsito y parque automotor · Bolivia",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATASETS = {
    "Parque · departamento y servicio": "parque_01_departamento_servicio_detalle.csv",
    "Parque · servicio y clase": "parque_02_servicio_clase_detalle.csv",
    "Parque · capacidad de carga": "parque_03_servicio_clase_carga_detalle.csv",
    "Parque · modelo del vehículo": "parque_04_servicio_clase_modelo_detalle.csv",
    "Parque · cilindrada": "parque_05_servicio_clase_cilindrada_detalle.csv",
    "Accidentes por departamento, clase y año": "01_modelo_accidentes_detallado.csv",
    "Personas heridas y muertas": "03_modelo_victimas_detallado.csv",
    "Infracciones, vehículos y autopartes robados": "02_modelo_seguridad_detallado.csv",
}
DATA_DIR = BASE_DIR
if not (DATA_DIR / next(iter(DATASETS.values()))).exists() and (BASE_DIR / "datasets_regresion_transito").exists():
    DATA_DIR = BASE_DIR / "datasets_regresion_transito"
MODEL_DIR = BASE_DIR / "modelos_entrenados"
if not MODEL_DIR.exists():
    for candidate in [BASE_DIR / "transito_entrenamiento_v2" / "modelos_entrenados",
                      BASE_DIR / "transito_entrenamiento_run" / "modelos_entrenados"]:
        if candidate.exists():
            MODEL_DIR = candidate
            break
TARGET_LABELS = {
    "crecimiento_parque_automotor": "Crecimiento del parque automotor",
    "accidentes_por_clase": "Accidentes por clase",
    "personas_heridas": "Personas heridas",
    "personas_muertas": "Personas muertas",
    "infracciones_transito": "Infracciones de tránsito",
    "vehiculos_robados": "Vehículos robados",
    "autopartes_robadas": "Autopartes robadas",
}

st.markdown(
    """
    <style>
      :root {color-scheme:light;}
      .stApp, [data-testid="stAppViewContainer"] {background-color:#f4f7fb; color:#172b4d;}
      .block-container {padding-top:1.6rem; padding-bottom:2.4rem; max-width:1550px;}
      [data-testid="stSidebar"] {background-color:#eef3f8; color:#172b4d; border-right:1px solid #dce5ee;}
      [data-testid="stSidebar"] [data-testid="stRadio"] label {font-weight:600; color:#203b5b;}
      .stMarkdown p, .stMarkdown li, .stText, [data-testid="stCaptionContainer"] {color:#34495e;}
      [data-testid="stCaptionContainer"] {color:#52657d!important;}
      [data-testid="stMetric"] {background:#fff; border:1px solid #dce5ee;
        padding:15px 18px; border-radius:14px; box-shadow:0 3px 12px rgba(23,43,77,.055);}
      [data-testid="stMetricLabel"] {color:#52657d;}
      [data-testid="stMetricValue"] {color:#172b4d;}
      [data-testid="stDataFrame"] {border:1px solid #dce5ee; border-radius:10px;}
      [data-testid="stDataFrame"] *, [data-testid="stTable"] * {color:#172b4d;}
      div[data-baseweb="select"] > div {background:#fff; color:#172b4d; border-color:#bdcbd9;}
      div[data-baseweb="select"] * {color:#172b4d;}
      [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input {background:#fff; color:#172b4d;}
      [data-testid="stDownloadButton"] button, [data-testid="stButton"] button {color:#17354d;}
      h1 {letter-spacing:-.035em; color:#172b4d;}
      h2, h3 {color:#203b5b;}
      .hero {background:linear-gradient(120deg,#102b46 0%,#176b78 100%); color:#fff;
        border-radius:22px; padding:30px 34px; margin:4px 0 22px;}
      .hero-kicker {text-transform:uppercase; letter-spacing:.14em; font-size:.76rem;
        font-weight:700; color:#a6e4de; margin:0 0 9px;}
      .hero h1 {color:#fff!important; font-size:2.45rem; margin:.1rem 0 .55rem;}
      .hero p {color:#e4f1f5; font-size:1.06rem; max-width:1000px; margin:0; line-height:1.65;}
      .step-card {background:#f5f8fb; border:1px solid #e0e9f0; border-radius:14px;
        padding:15px 16px; min-height:123px; color:#203b5b;}
      .step-card strong {color:#176b78;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def cargar_csv(ruta: str, modificado: float) -> pd.DataFrame:
    del modificado
    return pd.read_csv(ruta, encoding="utf-8-sig", low_memory=False)


def leer_archivo(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        st.error(f"No se encontró el archivo: {path}")
        return None
    try:
        return cargar_csv(str(path), path.stat().st_mtime)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"No se pudo leer {path.name}: {error}")
        return None


def normalizar(texto: object) -> str:
    value = unicodedata.normalize("NFKD", str(texto or ""))
    value = "".join(char for char in value if not unicodedata.combining(char)).strip().casefold()
    return re.sub(r"\s*\(\d+\)\s*$", "", value).strip()


DEPARTAMENTOS = {normalizar(x) for x in [
    "Chuquisaca", "La Paz", "Cochabamba", "Oruro", "Potosí", "Tarija",
    "Santa Cruz", "Beni", "Pando",
]}
SERVICIOS = {normalizar(x) for x in ["Particular", "Público", "Oficial", "TOTAL"]}


def graficar_tendencia(datos: pd.DataFrame, valor: str, titulo_y: str, serie: str = "serie") -> None:
    if datos.empty:
        st.info("No hay observaciones para este rango de años.")
        return
    datos = datos.copy()
    datos["anio"] = pd.to_numeric(datos["anio"], errors="coerce")
    datos[valor] = pd.to_numeric(datos[valor], errors="coerce")
    datos = datos.dropna(subset=["anio", valor])
    if datos.empty:
        st.info("No hay valores numéricos para graficar en este rango.")
        return
    series_count = datos[serie].nunique() if serie in datos else 1
    if serie not in datos:
        datos[serie] = "Total"
    encoding = dict(
        x=alt.X("anio:O", title="Año", axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{valor}:Q", title=titulo_y, scale=alt.Scale(zero=False)),
        tooltip=["anio:O", f"{serie}:N", alt.Tooltip(f"{valor}:Q", title=titulo_y, format=",")],
    )
    color = alt.Color(f"{serie}:N", title=None, scale=alt.Scale(scheme="tableau10"))
    line = alt.Chart(datos).mark_line(
        point=alt.OverlayMarkDef(filled=True, size=82), strokeWidth=3,
    ).encode(**encoding, color=color)
    layers = [line]
    if series_count == 1:
        area = alt.Chart(datos).mark_area(opacity=0.14, color="#168b93").encode(**encoding)
        layers.insert(0, area)
    latest = datos.sort_values("anio").groupby(serie, as_index=False).tail(1)
    labels = alt.Chart(latest).mark_text(align="left", dx=7, dy=-8, fontSize=11, fontWeight="bold").encode(
        x="anio:O", y=f"{valor}:Q", text=alt.Text(f"{valor}:Q", format=",.0f"), color=color,
    )
    layers.append(labels)
    st.altair_chart(alt.layer(*layers).properties(height=285), use_container_width=True)


def graficar_barras(datos: pd.DataFrame, categoria: str, valor: str, titulo: str, serie: str | None = None) -> None:
    if datos.empty:
        st.info("No hay desglose disponible para este gráfico.")
        return
    tooltip = [f"{categoria}:N", alt.Tooltip(f"{valor}:Q", title=titulo, format=",")]
    encodings = dict(
        y=alt.Y(f"{categoria}:N", sort="-x", title=None),
        x=alt.X(f"{valor}:Q", title=titulo, axis=alt.Axis(format="~s")),
        tooltip=tooltip,
    )
    if serie and datos[serie].nunique() > 1:
        encodings["color"] = alt.Color(f"{serie}:N", title=None, scale=alt.Scale(scheme="tableau10"))
        encodings["yOffset"] = alt.YOffset(f"{serie}:N")
        tooltip.append(f"{serie}:N")
    else:
        encodings["color"] = alt.value("#168b93")
    bars = alt.Chart(datos).mark_bar(cornerRadiusEnd=5).encode(**encodings)
    st.altair_chart(bars.properties(height=max(230, min(360, 28 * len(datos)))), use_container_width=True)


def _valor_en_intervalo(texto: object) -> bool:
    value = str(texto or "").strip()
    normal = normalizar(value)
    return bool(
        "sin especificar" in normal
        or value.startswith(("<", ">", "≤", "≥"))
        or re.search(r"\d.*[-–].*\d", value)
    )


def datos_graficos_csv(view: pd.DataFrame, filename: str) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    """Prepare de-duplicated national trends and a useful latest-year breakdown."""
    if "anio" not in view:
        return pd.DataFrame(), pd.DataFrame(), "", ""
    frame = view.copy()
    frame["anio"] = pd.to_numeric(frame["anio"], errors="coerce")
    if "valor_objetivo" in frame:
        value, unit = "valor_objetivo", "Cantidad"
    elif "vehiculos" in frame:
        value, unit = "vehiculos", "Vehículos"
    else:
        return pd.DataFrame(), pd.DataFrame(), "", ""
    frame[value] = pd.to_numeric(frame[value], errors="coerce")
    frame = frame.dropna(subset=["anio", value])

    if filename.startswith("parque_"):
        frame["categoria_normalizada"] = frame["etiqueta_categoria_original"].map(normalizar)
        total = frame[frame["categoria_normalizada"] == "total"]
        trend = total.groupby("anio", as_index=False)[value].sum()
        trend["serie"] = "Total Bolivia"
        latest_year = int(frame["anio"].max())
        if filename.startswith("parque_01"):
            breakdown = frame[
                frame["categoria_normalizada"].isin(DEPARTAMENTOS)
                & (frame["anio"] == latest_year)
            ].groupby("etiqueta_categoria_original", as_index=False)[value].sum()
            title = f"Vehículos por departamento · {latest_year}"
        else:
            categories = frame["categoria_normalizada"]
            if filename.startswith("parque_02"):
                keep = ~categories.isin(SERVICIOS)
            else:
                keep = frame["etiqueta_categoria_original"].map(_valor_en_intervalo)
            breakdown = frame[keep & (frame["anio"] == latest_year)].groupby(
                "etiqueta_categoria_original", as_index=False
            )[value].sum().nlargest(10, value)
            title = f"Categorías principales · {latest_year}"
        return trend.rename(columns={value: "valor"}), breakdown, unit, title

    trend_rows = []
    breakdown_rows = []
    for indicator, part in frame.groupby("variable_objetivo", dropna=False, sort=True):
        indicator = str(indicator)
        if "departamento" in part:
            national = part[part["departamento"].astype(str).str.casefold() == "bolivia"]
        else:
            national = pd.DataFrame()
        if "nivel_registro" in part and not national.empty:
            national = national[national["nivel_registro"].astype(str).str.startswith("total")]
        if national.empty and "nivel_registro" in part:
            dept_total = part[
                part["nivel_registro"].astype(str).isin(["total_departamento", "total_robo_vehiculos", "total_robo_autopartes"])
                & (part["departamento"].astype(str).str.casefold() != "bolivia")
            ]
            if not dept_total.empty:
                national = dept_total.groupby("anio", as_index=False)[value].sum()
        if not national.empty:
            national_series = national.groupby("anio", as_index=False)[value].sum()
            national_series["serie"] = indicator.replace("_", " ").title()
            trend_rows.append(national_series)

        if "nivel_registro" in part:
            dept_rows = part[
                part["nivel_registro"].astype(str).isin(["total_departamento", "total_robo_vehiculos", "total_robo_autopartes"])
                & (part["departamento"].astype(str).str.casefold() != "bolivia")
            ]
        else:
            dept_rows = pd.DataFrame()
        if dept_rows.empty and "nivel_registro" in part:
            dept_rows = part[
                part["nivel_registro"].astype(str).isin(["detalle_clase_departamento", "detalle_tipo_vehiculo"])
                & (part["departamento"].astype(str).str.casefold() != "bolivia")
            ]
        if not dept_rows.empty:
            dept_rows = dept_rows[dept_rows["anio"] == dept_rows["anio"].max()]
            dept_summary = dept_rows.groupby("departamento", as_index=False)[value].sum()
            dept_summary["serie"] = indicator.replace("_", " ").title()
            breakdown_rows.append(dept_summary)

    trend = pd.concat(trend_rows, ignore_index=True) if trend_rows else pd.DataFrame()
    breakdown = pd.concat(breakdown_rows, ignore_index=True) if breakdown_rows else pd.DataFrame()
    if not breakdown.empty:
        # Keep the 9 largest department values per measure for a readable ranking.
        breakdown = breakdown.sort_values(value, ascending=False).groupby("serie", as_index=False, group_keys=False).head(9)
    return trend.rename(columns={value: "valor"}), breakdown, unit, "Último dato disponible por departamento"


def titulo_principal(subtitulo: str) -> None:
    title, context = st.columns([3, 2], vertical_alignment="bottom")
    title.title("Tránsito y parque automotor en Bolivia")
    context.caption(subtitulo)


def cargar_series_nacionales() -> dict[str, pd.DataFrame]:
    """Return non-duplicated national totals used in the narrative pages."""
    series: dict[str, pd.DataFrame] = {}
    park = leer_archivo(DATA_DIR / "parque_01_departamento_servicio_detalle.csv")
    if park is not None:
        park["anio"] = pd.to_numeric(park["anio"], errors="coerce")
        park["vehiculos"] = pd.to_numeric(park["vehiculos"], errors="coerce")
        total = park[park["etiqueta_categoria_original"].map(normalizar) == "total"]
        series["Parque automotor"] = total.groupby("anio", as_index=False)["vehiculos"].sum()
        series["Parque automotor"] = series["Parque automotor"].rename(columns={"vehiculos": "valor"})

    specs = [
        ("Accidentes", "01_modelo_accidentes_detallado.csv", "accidentes_registrados"),
        ("Personas heridas", "03_modelo_victimas_detallado.csv", "personas_heridas"),
        ("Personas muertas", "03_modelo_victimas_detallado.csv", "personas_muertas"),
    ]
    cache: dict[str, pd.DataFrame] = {}
    for label, filename, target in specs:
        if filename not in cache:
            loaded = leer_archivo(DATA_DIR / filename)
            cache[filename] = loaded if loaded is not None else pd.DataFrame()
        frame = cache[filename]
        if frame.empty:
            continue
        part = frame[
            (frame["variable_objetivo"] == target)
            & (frame["nivel_registro"] == "total_nacional")
            & (frame["departamento"] == "Bolivia")
        ].copy()
        part["anio"] = pd.to_numeric(part["anio"], errors="coerce")
        part["valor_objetivo"] = pd.to_numeric(part["valor_objetivo"], errors="coerce")
        series[label] = part.groupby("anio", as_index=False)["valor_objetivo"].sum().rename(columns={"valor_objetivo": "valor"})
    return series


def indice_series(series: dict[str, pd.DataFrame], start_year: int = 2008) -> pd.DataFrame:
    rows = []
    for label, data in series.items():
        part = data[data["anio"] >= start_year].sort_values("anio").copy()
        if part.empty:
            continue
        base = part.iloc[0]["valor"]
        if pd.isna(base) or base == 0:
            continue
        part["indice"] = part["valor"] / base * 100
        part["serie"] = label
        rows.append(part[["anio", "indice", "serie"]])
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["anio", "indice", "serie"])


def filas_modelables() -> pd.DataFrame:
    """Build a clean descriptive sample, keeping one row at its modeling level."""
    specs = [
        ("Accidentes por clase", "01_modelo_accidentes_detallado.csv", "accidentes_registrados", "detalle_clase_departamento"),
        ("Infracciones", "02_modelo_seguridad_detallado.csv", "infracciones_transito", "total_departamento"),
        ("Vehículos robados", "02_modelo_seguridad_detallado.csv", "vehiculos_robados", "total_robo_vehiculos"),
        ("Autopartes robadas", "02_modelo_seguridad_detallado.csv", "autopartes_robadas", "total_robo_autopartes"),
        ("Personas heridas", "03_modelo_victimas_detallado.csv", "personas_heridas", "total_departamento"),
        ("Personas muertas", "03_modelo_victimas_detallado.csv", "personas_muertas", "total_departamento"),
    ]
    cache: dict[str, pd.DataFrame] = {}
    rows = []
    for label, filename, target, level in specs:
        if filename not in cache:
            loaded = leer_archivo(DATA_DIR / filename)
            cache[filename] = loaded if loaded is not None else pd.DataFrame()
        source = cache[filename]
        if source.empty:
            continue
        part = source[
            (source["variable_objetivo"] == target)
            & (source["nivel_registro"] == level)
            & (source["departamento"] != "Bolivia")
        ].copy()
        part["objetivo"] = label
        part["valor"] = pd.to_numeric(part["valor_objetivo"], errors="coerce")
        rows.append(part.dropna(subset=["valor"]))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def resumen_calidad_csv() -> pd.DataFrame:
    rows = []
    for label, filename in DATASETS.items():
        frame = leer_archivo(DATA_DIR / filename)
        if frame is None:
            continue
        years = pd.to_numeric(frame["anio"], errors="coerce").dropna() if "anio" in frame else pd.Series(dtype=float)
        rows.append({
            "conjunto": label,
            "filas": len(frame),
            "columnas": len(frame.columns),
            "años": f"{int(years.min())}–{int(years.max())}" if not years.empty else "—",
            "celdas_vacías": int(frame.isna().sum().sum()),
            "vacíos_%": 100 * frame.isna().sum().sum() / max(frame.size, 1),
            "filas_duplicadas_exactas": int(frame.duplicated().sum()),
        })
    return pd.DataFrame(rows)


def grafico_indice(datos: pd.DataFrame, height: int = 390) -> None:
    if datos.empty:
        st.info("No hay series comparables disponibles.")
        return
    line = alt.Chart(datos).mark_line(point=alt.OverlayMarkDef(filled=True, size=75), strokeWidth=3).encode(
        x=alt.X("anio:O", title="Año", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("indice:Q", title="Índice (2008 = 100)"),
        color=alt.Color("serie:N", title=None, scale=alt.Scale(scheme="tableau10")),
        tooltip=["anio:O", "serie:N", alt.Tooltip("indice:Q", title="Índice", format=".1f")],
    )
    st.altair_chart(line.properties(height=height), use_container_width=True)


def comparar_extremos(datos: pd.DataFrame, year_min: int | None = None, year_max: int | None = None) -> tuple[float, float, int, int] | None:
    part = datos.copy()
    part["anio"] = pd.to_numeric(part["anio"], errors="coerce")
    if year_min is not None:
        part = part[part["anio"] >= year_min]
    if year_max is not None:
        part = part[part["anio"] <= year_max]
    part = part.dropna(subset=["anio", "valor"]).sort_values("anio")
    if part.empty:
        return None
    first, last = part.iloc[0], part.iloc[-1]
    return float(first.valor), float(last.valor), int(first.anio), int(last.anio)


def resumen_outliers(datos: pd.DataFrame) -> pd.DataFrame:
    if datos.empty:
        return pd.DataFrame()
    rows = []
    for label, part in datos.groupby("objetivo", sort=False):
        values = pd.to_numeric(part["valor"], errors="coerce").dropna()
        if values.empty:
            continue
        q1, median, q3 = values.quantile([0.25, 0.5, 0.75])
        iqr = q3 - q1
        flagged = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
        rows.append({
            "Objetivo": label, "n": len(values), "Media": values.mean(), "Mediana": median,
            "Desv. estándar": values.std(), "Mínimo": values.min(), "Máximo": values.max(),
            "Atípicos IQR": flagged,
        })
    return pd.DataFrame(rows)


DEPARTAMENTO_LABELS = {normalizar(x): x for x in [
    "Chuquisaca", "La Paz", "Cochabamba", "Oruro", "Potosí", "Tarija",
    "Santa Cruz", "Beni", "Pando",
]}


def cargar_serie_departamental(indicador: str) -> pd.DataFrame:
    if indicador == "Parque automotor":
        source = leer_archivo(DATA_DIR / "parque_01_departamento_servicio_detalle.csv")
        if source is None:
            return pd.DataFrame(columns=["anio", "departamento", "valor"])
        source["departamento_key"] = source["etiqueta_categoria_original"].map(normalizar)
        source = source[source["departamento_key"].isin(DEPARTAMENTO_LABELS)].copy()
        source["departamento"] = source["departamento_key"].map(DEPARTAMENTO_LABELS)
        source["anio"] = pd.to_numeric(source["anio"], errors="coerce")
        source["valor"] = pd.to_numeric(source["vehiculos"], errors="coerce")
        return source.groupby(["anio", "departamento"], as_index=False)["valor"].sum().dropna()

    specs = {
        "Accidentes": ("01_modelo_accidentes_detallado.csv", "accidentes_registrados", "total_departamento"),
        "Personas heridas": ("03_modelo_victimas_detallado.csv", "personas_heridas", "total_departamento"),
        "Personas muertas": ("03_modelo_victimas_detallado.csv", "personas_muertas", "total_departamento"),
        "Infracciones": ("02_modelo_seguridad_detallado.csv", "infracciones_transito", "total_departamento"),
        "Vehículos robados": ("02_modelo_seguridad_detallado.csv", "vehiculos_robados", "total_robo_vehiculos"),
        "Autopartes robadas": ("02_modelo_seguridad_detallado.csv", "autopartes_robadas", "total_robo_autopartes"),
    }
    if indicador not in specs:
        return pd.DataFrame(columns=["anio", "departamento", "valor"])
    filename, target, level = specs[indicador]
    source = leer_archivo(DATA_DIR / filename)
    if source is None:
        return pd.DataFrame(columns=["anio", "departamento", "valor"])
    part = source[
        (source["variable_objetivo"] == target)
        & (source["nivel_registro"] == level)
        & (source["departamento"] != "Bolivia")
    ].copy()
    part["anio"] = pd.to_numeric(part["anio"], errors="coerce")
    part["valor"] = pd.to_numeric(part["valor_objetivo"], errors="coerce")
    return part[["anio", "departamento", "valor"]].dropna()


def cargar_clases_accidente(departamento: str, year_range: tuple[int, int]) -> pd.DataFrame:
    source = leer_archivo(DATA_DIR / "01_modelo_accidentes_detallado.csv")
    if source is None:
        return pd.DataFrame()
    part = source[
        (source["nivel_registro"] == "detalle_clase_departamento")
        & (source["departamento"] == departamento)
    ].copy()
    part["anio"] = pd.to_numeric(part["anio"], errors="coerce")
    part["valor"] = pd.to_numeric(part["valor_objetivo"], errors="coerce")
    return part[part["anio"].between(year_range[0], year_range[1])].dropna(subset=["anio", "valor"])


with st.sidebar:
    st.markdown("## 🚗 Tránsito Bolivia")
    st.caption("Presentación interactiva del proyecto")
    st.divider()
    seccion = st.radio(
        "Recorrido del proyecto",
        ["Inicio", "Preparación y calidad", "Explorar CSV", "Modelos", "Storytelling", "Dashboard ejecutivo", "Conclusiones"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("**Fuente principal**  \nInstituto Nacional de Estadística (INE) · registros de la Policía Boliviana")
    st.caption("**Cobertura**  \nBolivia y sus nueve departamentos")


if seccion == "Inicio":
    history = cargar_series_nacionales()
    park = history.get("Parque automotor", pd.DataFrame())
    accidents = history.get("Accidentes", pd.DataFrame())
    injuries = history.get("Personas heridas", pd.DataFrame())
    deaths = history.get("Personas muertas", pd.DataFrame())

    st.markdown(
        "<section class='hero'><div class='hero-kicker'>Análisis de datos · Bolivia</div>"
        "<h1>Parque automotor y seguridad vial</h1>"
        "<p>¿Qué patrones temporales y territoriales relacionan el crecimiento de los vehículos con los accidentes, "
        "las personas heridas y fallecidas, y otros indicadores viales? Esta presentación recorre los datos del INE, "
        "su preparación, los modelos exploratorios y el dashboard.</p></section>",
        unsafe_allow_html=True,
    )
    st.markdown("## Objetivos del proyecto")
    st.markdown(
        "<div class='step-card'><strong>Objetivo general</strong><br>"
        "Analizar los patrones temporales y territoriales que relacionan el crecimiento del parque automotor "
        "con los indicadores de seguridad vial en Bolivia, y presentar escenarios exploratorios para 2025–2030.</div>",
        unsafe_allow_html=True,
    )
    objective_cols = st.columns(2)
    objective_items = [
        "Describir la evolución y distribución departamental del parque automotor y de los indicadores viales.",
        "Explorar la asociación entre el crecimiento vehicular, los accidentes, las víctimas y las infracciones.",
        "Construir modelos y proyecciones con los registros históricos disponibles.",
        "Evaluar el desempeño de los modelos y comunicar sus resultados y limitaciones.",
    ]
    with objective_cols[0]:
        for item in objective_items[:2]:
            st.markdown(f"- {item}")
    with objective_cols[1]:
        for item in objective_items[2:]:
            st.markdown(f"- {item}")

    overview = st.columns(2)
    with overview[0], st.container(border=True):
        st.markdown("### El análisis")
        st.write("Se organizan series históricas del INE, se comparan tendencias y se exploran asociaciones con regresión lineal.")
    with overview[1], st.container(border=True):
        st.markdown("### El resultado")
        st.write("Un dashboard permite consultar datos, preparación, validación y escenarios con filtros por indicador y territorio.")

    st.markdown("### Recorrido de la presentación")
    journey = st.columns(7)
    journey_items = [
        ("1. Objetivos", "Propósito del análisis"),
        ("2. Problema", "Pregunta y relevancia"),
        ("3. Datos", "Cobertura y fuentes"),
        ("4. Preparación", "Calidad y transformaciones"),
        ("5. Modelos", "Escenarios y métricas"),
        ("6. Dashboard", "Exploración interactiva"),
        ("7. Conclusiones", "Síntesis y límites"),
    ]
    for col, (heading, detail) in zip(journey, journey_items):
        with col:
            st.markdown(f"<div class='step-card'><strong>{heading}</strong><br>{detail}</div>", unsafe_allow_html=True)
    st.caption("Avanza por las secciones desde el menú lateral. Las pestañas de exploración y modelos permiten profundizar en cada tema.")

    st.markdown("### Indicadores destacados")
    cards = st.columns(4)
    park_extremes = comparar_extremos(park, 2003, 2024) if not park.empty else None
    accident_extremes = comparar_extremos(accidents, 2008, 2024) if not accidents.empty else None
    injury_extremes = comparar_extremos(injuries, 2008, 2024) if not injuries.empty else None
    death_extremes = comparar_extremos(deaths, 2008, 2024) if not deaths.empty else None
    if park_extremes:
        cards[0].metric("Parque registrado · 2003", f"{park_extremes[0]:,.0f}")
        cards[1].metric("Parque registrado · 2024", f"{park_extremes[1]:,.0f}", f"{(park_extremes[1]/park_extremes[0]-1)*100:+.1f}% desde 2003")
    if accident_extremes:
        cards[2].metric("Accidentes registrados · 2024", f"{accident_extremes[1]:,.0f}", f"{(accident_extremes[1]/accident_extremes[0]-1)*100:+.1f}% desde 2008")
    if death_extremes:
        cards[3].metric("Personas muertas · 2024", f"{death_extremes[1]:,.0f}", f"{(death_extremes[1]/death_extremes[0]-1)*100:+.1f}% desde 2008")

    problem_col, value_col = st.columns([1.05, 1])
    with problem_col:
        st.subheader("El problema concreto")
        st.write("Autoridades y ciudadanía necesitan entender si el aumento de vehículos coincide con cambios en accidentes, lesiones y muertes, y dónde se concentran esos cambios.")
        st.info("Pregunta guía: ¿qué patrones temporales y territoriales relacionan el crecimiento del parque con los resultados de seguridad vial en Bolivia?")
    with value_col:
        st.subheader("Qué permiten responder los datos")
        st.write("Los cuadros del INE reúnen parque por departamento y características del vehículo, accidentes por clase, víctimas, infracciones y robos. La app permite recorrer tendencias, distribuciones y diferencias territoriales en lugar de limitarse a una cifra nacional.")
        st.warning("Son conteos administrativos: no incluyen kilómetros recorridos ni exposición efectiva al tránsito. Los modelos exploran asociaciones y escenarios; no demuestran causalidad.")

    st.subheader("Una lectura conjunta de las tendencias")
    st.caption("Índice para comparar magnitudes distintas: primer dato común, 2008 = 100. No representa tasas de riesgo.")
    grafico_indice(indice_series(history), 390)
    st.markdown("**Alcance temporal:** parque automotor, 2003–2024; accidentes y víctimas, 2008–2024; infracciones, 2004–2024; robos, según serie publicada por el INE.")
    st.markdown("**Fuentes:** cuadros estadísticos del Instituto Nacional de Estadística (INE) compartidos para este proyecto. Los periodos difieren entre indicadores y se indican en cada conjunto.")
    with st.expander("Cómo leer esta presentación"):
        st.markdown(
            "- **Preparación y calidad:** origen de los CSV, cobertura, valores ausentes, duplicados y diagnóstico exploratorio.\n"
            "- **Explorar CSV:** tendencias y desgloses con filas disponibles para consulta y descarga.\n"
            "- **Modelos:** proyecciones exploratorias 2025–2030 y métricas del periodo de validación.\n"
            "- **Storytelling:** una síntesis de la evidencia en tres estructuras narrativas.\n"
            "- **Dashboard ejecutivo:** resumen nacional, comparación departamental y seguimiento operativo.\n"
            "- **Conclusiones:** síntesis de tendencias, alcance de los modelos y límites del análisis."
        )

elif seccion == "Preparación y calidad":
    titulo_principal("Cómo se prepararon y exploraron los datos")
    st.markdown("## Del Excel del INE a tablas analizables")
    st.write("Los cinco cuadros de parque y los archivos de accidentes, víctimas y seguridad se convirtieron a CSV largos: una observación por año, categoría y, cuando corresponde, departamento. Se conservan la etiqueta original, el archivo y la fila de origen para poder rastrear cada registro.")
    steps = st.columns(4)
    steps[0].markdown("**1 · Ingesta**  \nLectura de los ocho cuadros y conservación del origen.")
    steps[1].markdown("**2 · Estandarización**  \nAño y conteos numéricos; departamentos y etiquetas consistentes.")
    steps[2].markdown("**3 · Niveles**  \nSeparación entre total nacional, total departamental y detalle.")
    steps[3].markdown("**4 · Análisis**  \nDescriptivos, distribución, diagnóstico IQR y panel temporal.")

    quality = resumen_calidad_csv()
    if not quality.empty:
        st.subheader("Cobertura y vacíos por archivo")
        q1, q2 = st.columns([1.4, 1])
        with q1:
            missing_chart = alt.Chart(quality).mark_bar(cornerRadiusEnd=4, color="#3478a3").encode(
                y=alt.Y("conjunto:N", sort="-x", title=None),
                x=alt.X("vacíos_%:Q", title="Celdas vacías (%)", axis=alt.Axis(format=".1f")),
                tooltip=["conjunto:N", "filas:Q", "celdas_vacías:Q", alt.Tooltip("vacíos_%:Q", format=".2f"), "filas_duplicadas_exactas:Q"],
            ).properties(height=350)
            q1.altair_chart(missing_chart, use_container_width=True)
        with q2:
            st.dataframe(quality.rename(columns={
                "conjunto": "Conjunto", "filas": "Filas", "columnas": "Columnas", "años": "Periodo",
                "celdas_vacías": "Vacíos", "vacíos_%": "Vacíos %", "filas_duplicadas_exactas": "Duplicados exactos",
            }), use_container_width=True, hide_index=True, height=360)

    st.subheader("Nulos, duplicados y valores atípicos")
    n1, n2, n3 = st.columns(3)
    total_missing = int(quality["celdas_vacías"].sum()) if not quality.empty else 0
    total_exact_dupes = int(quality["filas_duplicadas_exactas"].sum()) if not quality.empty else 0
    n1.metric("Celdas vacías preservadas", f"{total_missing:,}")
    n2.metric("Filas exactamente duplicadas", f"{total_exact_dupes:,}")
    n3.metric("Tratamiento", "Sin imputación automática")
    st.info("Los vacíos indican que el dato no se publicó o no aplica a ese nivel; no se reemplazan por cero. Las filas de total y detalle pueden coexistir y no deben sumarse entre sí. Los valores atípicos se señalan para revisión, no se eliminan automáticamente: un máximo puede representar un evento real o un cambio de registro.")

    sample = filas_modelables()
    descriptive = resumen_outliers(sample)
    if not descriptive.empty:
        st.subheader("Descriptivos por objetivo · nivel usado para modelar")
        left, right = st.columns([1.3, 1])
        with left:
            st.dataframe(descriptive.round(2), use_container_width=True, hide_index=True)
        with right:
            if "objetivo" in sample.columns:
                box = alt.Chart(sample).mark_boxplot(extent="min-max", size=34).encode(
                    x=alt.X("valor:Q", title="Valor observado"),
                    color=alt.Color("objetivo:N", legend=None),
                    tooltip=[alt.Tooltip("valor:Q", format=",")],
                ).properties(height=62).facet(row=alt.Row("objetivo:N", title=None, header=alt.Header(labelFontSize=11)))
                box = box.resolve_scale(x="independent")
                st.altair_chart(box, use_container_width=True)
            outlier_chart = alt.Chart(descriptive).mark_bar(color="#e77b36", cornerRadiusEnd=4).encode(
                y=alt.Y("Objetivo:N", sort="-x", title=None),
                x=alt.X("Atípicos IQR:Q", title="Registros fuera de 1.5 × IQR"),
                tooltip=["Objetivo:N", "Atípicos IQR:Q", "n:Q"],
            ).properties(height=240)
            st.altair_chart(outlier_chart, use_container_width=True)
        st.caption("El rango intercuartílico (IQR) se usa aquí como diagnóstico exploratorio, calculado solo sobre el nivel válido de cada objetivo y sin mezclar agregados con componentes.")

    st.subheader("Transformaciones para el modelado")
    st.write("Se usan el año, el departamento y el parque automotor como predictores; para algunos modelos también se incluye el resultado del año previo. Se reserva un bloque de años recientes para validación temporal, en vez de mezclar aleatoriamente años futuros con el entrenamiento.")
    st.warning("Algunos indicadores tienen pocos años y/o baja capacidad de validación. Las métricas y las advertencias por objetivo están visibles en la vista de Modelos.")

elif seccion == "Explorar CSV":
    titulo_principal("Datos del INE · por tema y evolución")
    with st.sidebar:
        st.markdown("### Filtro común")
        year_range = st.slider("Gestiones", 2003, 2025, (2003, 2025))
        st.caption("El filtro se aplica a los ocho conjuntos.")

    st.caption("Orden de lectura: tamaño y composición del parque, siniestros y víctimas, y luego infracciones y robos. Los gráficos usan totales nacionales o desgloses compatibles para evitar sumar niveles duplicados.")
    for idx, (label, filename) in enumerate(DATASETS.items()):
        if idx == 0:
            st.markdown("## 1 · Parque automotor")
        elif idx == 5:
            st.markdown("## 2 · Accidentes y víctimas")
        elif idx == 7:
            st.markdown("## 3 · Seguridad vial y robos")

        path = DATA_DIR / filename
        df = leer_archivo(path)
        if df is None:
            continue
        view = df.copy()
        if "anio" in view.columns:
            years = pd.to_numeric(view["anio"], errors="coerce")
            view = view[years.between(year_range[0], year_range[1])].copy()
            view["anio"] = pd.to_numeric(view["anio"], errors="coerce")

        with st.container(border=True):
            st.markdown(f"### {label}")
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Filas en el rango", f"{len(view):,}")
            k2.metric("Columnas", f"{len(df.columns):,}")
            if "anio" in df.columns:
                all_years = pd.to_numeric(df["anio"], errors="coerce").dropna()
                k3.metric("Años disponibles", f"{int(all_years.min())}–{int(all_years.max())}" if not all_years.empty else "—")
            else:
                k3.metric("Años disponibles", "—")
            k4.metric("Vacíos en el rango", f"{int(view.isna().sum().sum()):,}")

            chart_col, table_col = st.columns([3, 2])
            trend, breakdown, unit, breakdown_title = datos_graficos_csv(view, filename)
            with chart_col:
                st.markdown("**Evolución del total nacional**")
                graficar_tendencia(trend, "valor", unit or "Cantidad")
                if filename == "01_modelo_accidentes_detallado.csv":
                    class_rows = view[
                        (view["nivel_registro"] == "detalle_clase_nacional")
                        & (view["departamento"] == "Bolivia")
                    ].copy()
                    if not class_rows.empty:
                        class_rows["anio"] = pd.to_numeric(class_rows["anio"], errors="coerce")
                        class_rows["valor"] = pd.to_numeric(class_rows["valor_objetivo"], errors="coerce")
                        st.markdown("**Accidentes nacionales por clase · evolución anual**")
                        class_trend = class_rows.groupby(
                            ["anio", "categoria_objetivo"], as_index=False
                        )["valor"].sum().rename(columns={"categoria_objetivo": "serie"})
                        graficar_tendencia(class_trend, "valor", "Accidentes")
                        latest_class_year = int(class_trend["anio"].max())
                        class_ranking = class_trend[class_trend["anio"] == latest_class_year].rename(
                            columns={"serie": "clase"}
                        )
                        st.markdown(f"**Clases con más registros · {latest_class_year}**")
                        graficar_barras(class_ranking, "clase", "valor", "Accidentes")
                if not breakdown.empty:
                    st.markdown(f"**{breakdown_title}**")
                    category = "departamento" if "departamento" in breakdown.columns else "etiqueta_categoria_original"
                    value = "valor_objetivo" if "valor_objetivo" in breakdown.columns else "vehiculos"
                    series = "serie" if "serie" in breakdown.columns and breakdown["serie"].nunique() > 1 else None
                    graficar_barras(breakdown, category, value, unit or "Cantidad", serie=series)
                else:
                    st.info("Este conjunto no tiene un desglose comparable para el último año del filtro.")
                if filename.startswith("parque_03") or filename.startswith("parque_04") or filename.startswith("parque_05"):
                    st.caption("Las categorías corresponden a intervalos de carga, año-modelo o cilindrada; se agregan entre clases de vehículo y servicio.")

            with table_col:
                st.markdown("**Vista previa de las filas originales**")
                st.dataframe(view.head(12), use_container_width=True, hide_index=True, height=340)
                st.download_button(
                    "Descargar este CSV filtrado",
                    view.to_csv(index=False).encode("utf-8-sig"),
                    file_name=path.name.replace(".csv", "_filtrado.csv"),
                    mime="text/csv",
                    key=f"download_dataset_{idx}",
                )

elif seccion == "Modelos":
    titulo_principal("Pronósticos de modelos · Bolivia · 2025–2030")
    metrics_path = MODEL_DIR / "metricas_validacion.csv"
    forecast_path = MODEL_DIR / "pronosticos_modelos_2025_2030.csv"
    metrics = leer_archivo(metrics_path)
    forecasts = leer_archivo(forecast_path)
    if metrics is None or forecasts is None:
        st.stop()

    forecasts = forecasts[pd.to_numeric(forecasts["anio"], errors="coerce").between(2025, 2030)].copy()
    forecasts["prediccion"] = pd.to_numeric(forecasts["prediccion"], errors="coerce")
    forecasts["anio"] = pd.to_numeric(forecasts["anio"], errors="coerce").astype(int)
    for col in ["R2_prueba", "MAE_prueba", "RMSE_prueba"]:
        metrics[col] = pd.to_numeric(metrics[col], errors="coerce")

    st.caption("Primero se muestran el parque y su crecimiento; luego los siniestros y víctimas; al final, infracciones y robos. Todas las gráficas de esta sección contienen solo pronósticos, sin datos reales históricos.")
    st.download_button("Descargar pronósticos 2025–2030", forecasts.to_csv(index=False).encode("utf-8-sig"),
                       "pronosticos_modelos_2025_2030.csv", "text/csv")

    objective_order = [name for name in TARGET_LABELS if name in forecasts["objetivo"].unique()]
    for objective in objective_order:
        if objective == "crecimiento_parque_automotor":
            st.markdown("## 1 · Parque automotor")
        elif objective == "accidentes_por_clase":
            st.markdown("## 2 · Accidentes y víctimas")
        elif objective == "infracciones_transito":
            st.markdown("## 3 · Seguridad vial y robos")

        objective_metrics = metrics[metrics["objetivo"] == objective].sort_values("R2_prueba", ascending=False)
        title = TARGET_LABELS.get(objective, objective)
        forecast_obj = forecasts[forecasts["objetivo"] == objective].copy()
        if forecast_obj.empty:
            continue
        is_fleet = objective == "crecimiento_parque_automotor"
        metric_col = "parque_automotor_estimado" if is_fleet else "prediccion"
        by_department = forecast_obj.groupby(["anio", "departamento"], as_index=False)[metric_col].sum()
        national = forecast_obj.groupby("anio", as_index=False).agg(
            estimacion=(metric_col, "sum"),
            parque=("parque_automotor_estimado", "sum"),
            aumento=("aumento_parque_estimado", "sum"),
        )
        first_value = float(national.iloc[0]["estimacion"])
        last_value = float(national.iloc[-1]["estimacion"])
        change = last_value - first_value
        change_pct = (change / first_value * 100) if first_value else 0

        with st.container(border=True):
            st.markdown(f"### {title}")
            method_used = str(forecast_obj["modelo"].iloc[0]).replace("_", " ")
            st.caption(f"Método: {method_used}. La regresión lineal produce una tendencia simple; los gráficos complementarios muestran su distribución territorial y el cambio entre años.")

            cards = st.columns(4)
            label_first = "Parque estimado 2025" if is_fleet else "Estimación 2025"
            label_last = "Parque estimado 2030" if is_fleet else "Estimación 2030"
            cards[0].metric(label_first, f"{first_value:,.0f}")
            cards[1].metric(label_last, f"{last_value:,.0f}")
            cards[2].metric("Cambio 2025–2030", f"{change:+,.0f}", f"{change_pct:+.1f}%")
            if not objective_metrics.empty:
                best = objective_metrics.iloc[0]
                cards[3].metric("R² de validación", f"{best['R2_prueba']:.3f}")
                if best["R2_prueba"] < 0:
                    st.warning("R² negativo: la regresión no representa bien la variación reservada. Toma el pronóstico como escenario exploratorio.")
                elif best["R2_prueba"] < 0.3:
                    st.warning("R² bajo: usa este pronóstico con cautela.")
            else:
                cards[3].metric("R² de validación", "—")

            national_col, rank_col = st.columns([1.25, 1])
            with national_col:
                st.markdown("**Trayectoria nacional de seis años**")
                y_label = "Parque automotor estimado" if is_fleet else "Estimación nacional"
                area = alt.Chart(national).mark_area(color="#15949b", opacity=0.18).encode(
                    x=alt.X("anio:O", title="Año", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("estimacion:Q", title=y_label, scale=alt.Scale(zero=False)),
                    tooltip=["anio:O", alt.Tooltip("estimacion:Q", title=y_label, format=",")],
                )
                line = alt.Chart(national).mark_line(
                    point=alt.OverlayMarkDef(filled=True, color="#e77b36", size=100),
                    strokeWidth=4, color="#126f82",
                ).encode(
                    x=alt.X("anio:O", title="Año", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("estimacion:Q", title=y_label, scale=alt.Scale(zero=False)),
                    tooltip=["anio:O", alt.Tooltip("estimacion:Q", title=y_label, format=",")],
                )
                end_label = alt.Chart(national.tail(1)).mark_text(
                    align="left", dx=8, dy=-10, fontSize=13, fontWeight="bold", color="#126f82",
                ).encode(
                    x="anio:O", y="estimacion:Q", text=alt.Text("estimacion:Q", format=",.0f"),
                )
                st.altair_chart(alt.layer(area, line, end_label).properties(height=330), use_container_width=True)
                if objective == "accidentes_por_clase":
                    st.markdown("**Pronóstico nacional por clase de accidente**")
                    class_series = forecast_obj.groupby(
                        ["anio", "categoria_objetivo"], as_index=False
                    )["prediccion"].sum()
                    class_chart = alt.Chart(class_series).mark_line(
                        point=alt.OverlayMarkDef(filled=True, size=70), strokeWidth=2.5,
                    ).encode(
                        x=alt.X("anio:O", title="Año", axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("prediccion:Q", title="Accidentes estimados", scale=alt.Scale(zero=False)),
                        color=alt.Color("categoria_objetivo:N", title="Clase", scale=alt.Scale(scheme="tableau10")),
                        tooltip=["anio:O", alt.Tooltip("categoria_objetivo:N", title="Clase"),
                                 alt.Tooltip("prediccion:Q", title="Estimación", format=",")],
                    ).properties(height=320)
                    st.altair_chart(class_chart, use_container_width=True)
                if is_fleet:
                    additions = national[["anio", "aumento"]].rename(columns={"aumento": "vehiculos_nuevos"})
                    st.markdown("**Aumento anual estimado del parque**")
                    additions_chart = alt.Chart(additions).mark_bar(cornerRadiusTopLeft=5, cornerRadiusTopRight=5, color="#e77b36").encode(
                        x=alt.X("anio:O", title="Año", axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("vehiculos_nuevos:Q", title="Vehículos añadidos", scale=alt.Scale(zero=False)),
                        tooltip=["anio:O", alt.Tooltip("vehiculos_nuevos:Q", title="Aumento", format=",")],
                    ).properties(height=220)
                    st.altair_chart(additions_chart, use_container_width=True)
                else:
                    delta = national[["anio", "estimacion"]].copy()
                    delta["cambio_anual"] = delta["estimacion"].diff()
                    delta = delta.dropna()
                    delta["direccion"] = delta["cambio_anual"].map(lambda v: "Sube" if v >= 0 else "Baja")
                    st.markdown("**Cambio anual dentro del pronóstico**")
                    delta_chart = alt.Chart(delta).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
                        x=alt.X("anio:O", title="Año", axis=alt.Axis(labelAngle=0)),
                        y=alt.Y("cambio_anual:Q", title="Cambio frente al año anterior"),
                        color=alt.Color("direccion:N", title=None, scale=alt.Scale(domain=["Sube", "Baja"], range=["#159c77", "#e77b36"])),
                        tooltip=["anio:O", "direccion:N", alt.Tooltip("cambio_anual:Q", title="Cambio", format=",.0f")],
                    ).properties(height=220)
                    st.altair_chart(delta_chart, use_container_width=True)

            with rank_col:
                st.markdown("**Departamentos en 2030**")
                ranking = by_department[by_department["anio"] == 2030].sort_values(metric_col, ascending=False)
                ranking = ranking.rename(columns={metric_col: "estimacion"})
                rank_chart = alt.Chart(ranking).mark_bar(cornerRadiusEnd=5, color="#3478a3").encode(
                    y=alt.Y("departamento:N", sort="-x", title=None),
                    x=alt.X("estimacion:Q", title=y_label, axis=alt.Axis(format="~s")),
                    tooltip=["departamento:N", alt.Tooltip("estimacion:Q", title=y_label, format=",")],
                ).properties(height=330)
                st.altair_chart(rank_chart, use_container_width=True)

                st.markdown("**Mapa de intensidad · departamento × año**")
                by_department = by_department.rename(columns={metric_col: "estimacion"})
                department_order = ranking["departamento"].tolist()
                heatmap = alt.Chart(by_department).mark_rect(cornerRadius=3, stroke="white", strokeWidth=2).encode(
                    x=alt.X("anio:O", title="Año", axis=alt.Axis(labelAngle=0)),
                    y=alt.Y("departamento:N", title=None, sort=department_order),
                    color=alt.Color("estimacion:Q", title="Estimación", scale=alt.Scale(scheme="tealblues")),
                    tooltip=["departamento:N", "anio:O", alt.Tooltip("estimacion:Q", title=y_label, format=",")],
                ).properties(height=310)
                st.altair_chart(heatmap, use_container_width=True)
                if objective == "accidentes_por_clase":
                    class_2030 = class_series[class_series["anio"] == 2030].rename(
                        columns={"categoria_objetivo": "clase"}
                    )
                    st.markdown("**Clases de accidente · ranking 2030**")
                    graficar_barras(class_2030, "clase", "prediccion", "Accidentes estimados")

            st.dataframe(national[["anio", "estimacion"]].rename(columns={"estimacion": y_label}),
                         use_container_width=True, hide_index=True)

    st.markdown("## Métricas de validación")
    st.caption("Se muestran después de los pronósticos para separar desempeño interno de las gráficas futuras.")
    metrics_view = metrics.drop(columns=["periodo_prueba"], errors="ignore").copy()
    metrics_view["objetivo"] = metrics_view["objetivo"].map(TARGET_LABELS).fillna(metrics_view["objetivo"])
    st.dataframe(metrics_view, use_container_width=True, hide_index=True)
    st.download_button("Descargar todas las métricas", metrics.to_csv(index=False).encode("utf-8-sig"),
                       "metricas_validacion.csv", "text/csv")

elif seccion == "Storytelling":
    titulo_principal("La misma evidencia en tres estructuras narrativas")
    history = cargar_series_nacionales()
    index_data = indice_series(history)
    park = history.get("Parque automotor", pd.DataFrame())
    accidents = history.get("Accidentes", pd.DataFrame())
    injuries = history.get("Personas heridas", pd.DataFrame())
    deaths = history.get("Personas muertas", pd.DataFrame())
    park_change = comparar_extremos(park, 2003, 2024) if not park.empty else None
    accident_change = comparar_extremos(accidents, 2008, 2024) if not accidents.empty else None
    injury_change = comparar_extremos(injuries, 2008, 2024) if not injuries.empty else None
    death_change = comparar_extremos(deaths, 2008, 2024) if not deaths.empty else None

    st.markdown("La narrativa compara las series históricas publicadas. El índice pone todos los indicadores en una escala común, pero no convierte los conteos en una medida causal ni de riesgo individual.")
    star_tab, pixar_tab, hero_tab = st.tabs(["STAR", "Pixar", "Viaje del héroe"])
    with star_tab:
        st.subheader("STAR · Situación, tarea, acción, resultado")
        a, b = st.columns([1, 1.2])
        with a:
            park_text = f"Entre {park_change[2]} y {park_change[3]}, el total registrado pasó de **{park_change[0]:,.0f}** a **{park_change[1]:,.0f}** vehículos." if park_change else "La serie del parque permite observar su evolución histórica."
            st.markdown(f"**Situación**  \nEl registro de vehículos se expande y los resultados viales pueden seguir trayectorias diferentes. {park_text}")
            st.markdown("**Tarea**  \nDescribir cómo evolucionan accidentes, lesiones y muertes, e identificar diferencias territoriales que merecen atención.")
            st.markdown("**Acción**  \nSe homologaron años y departamentos, se separaron totales de desgloses y se compararon tendencias nacionales y departamentales. La regresión se evaluó con un bloque temporal reservado.")
            accident_text = f"Los accidentes registrados cambiaron {((accident_change[1]/accident_change[0]-1)*100):+.1f}% entre 2008 y 2024." if accident_change else "La serie de accidentes no está disponible."
            injury_text = f"Las personas heridas cambiaron {((injury_change[1]/injury_change[0]-1)*100):+.1f}% y las muertes {((death_change[1]/death_change[0]-1)*100):+.1f}% en ese periodo." if injury_change and death_change else "Las series de víctimas no están completas."
            st.markdown(f"**Resultado**  \n{accident_text} {injury_text}")
            st.caption("Lectura: los conteos no se mueven todos en la misma dirección. El tamaño del parque, por sí solo, no explica severidad ni exposición al tránsito.")
        with b:
            st.markdown("**Evolución relativa · 2008 = 100**")
            grafico_indice(index_data)

    with pixar_tab:
        st.subheader("Pixar · una historia en seis pasos")
        pixar_steps = [
            ("Érase una vez", "Bolivia registraba el parque automotor año a año en cuadros del INE."),
            ("Cada año", f"El parque llegó a {park_change[1]:,.0f} vehículos en 2024, desde {park_change[0]:,.0f} en 2003." if park_change else "La serie del parque automotor está disponible para estudiar su cambio."),
            ("Hasta que un día", "Apareció una pregunta pública: ¿el crecimiento del número de vehículos coincide con más accidentes o con consecuencias más graves?"),
            ("Por eso", "Se reunieron accidentes, víctimas, infracciones, robos y desgloses del parque con claves anuales y geográficas comunes."),
            ("Por eso", "Se exploraron las tendencias, se cuidó no sumar los totales junto con sus componentes y se probaron regresiones con validación temporal."),
            ("Hasta que finalmente", f"{accident_text} {injury_text} La lectura requiere mirar frecuencia, gravedad y territorio por separado."),
        ]
        for i in range(0, len(pixar_steps), 2):
            cols = st.columns(2)
            for col, (heading, body) in zip(cols, pixar_steps[i:i+2]):
                with col:
                    with st.container(border=True):
                        st.markdown(f"**{heading}**")
                        st.write(body)
        grafico_indice(index_data, 370)
        st.caption("La diferencia entre tendencias describe una asociación agregada; no prueba que el parque cause por sí solo los cambios observados.")

    with hero_tab:
        st.subheader("Viaje del héroe · de registros dispersos a una pregunta pública")
        stages = [
            ("1 · Mundo ordinario", "Cinco cuadros describen el parque por distintas dimensiones; otros cuadros registran accidentes, víctimas, infracciones y robos."),
            ("2 · Llamado", "El parque crece varias veces respecto a 2003 y surge la necesidad de entender qué ocurre con la seguridad vial."),
            ("3 · Cruce del umbral", "Se transforman los Excel en tablas largas y comparables por año, departamento y categoría."),
            ("4 · Pruebas", "Los años no coinciden entre fuentes, hay celdas sin dato y conviven totales con desgloses. La limpieza preserva vacíos y evita doble conteo."),
            ("5 · Hallazgo", "Los indicadores no siguen una sola curva: el conteo de accidentes, el de heridos y el de fallecidos cambian de forma diferente."),
            ("6 · Regreso con el elixir", "El producto final es un dashboard para contrastar magnitudes, explorar departamentos y leer pronósticos con cautela, sin confundir asociación con causalidad."),
        ]
        for i in range(0, len(stages), 3):
            cols = st.columns(3)
            for col, (heading, body) in zip(cols, stages[i:i+3]):
                with col:
                    with st.container(border=True):
                        st.markdown(f"**{heading}**")
                        st.write(body)
        grafico_indice(index_data, 370)
        st.info("La siguiente etapa del análisis debe incorporar exposición al tránsito (por ejemplo, kilómetros recorridos) y contexto de vías y fiscalización para explicar mejor las diferencias.")

elif seccion == "Dashboard ejecutivo":
    titulo_principal("Dashboard por nivel de decisión")
    dashboard_levels = {
        "Gerencial · decisión grupal": "Vista nacional para reconocer tendencias y orientar prioridades generales.",
        "Semigerencial · decisión intermedia": "Comparación entre departamentos para decidir dónde profundizar recursos y seguimiento.",
        "Nivel base · seguimiento operativo": "Detalle por departamento y categoría para el monitoreo cercano. Los CSV no contienen datos por sucursal.",
    }
    dashboard_type = st.selectbox("Tipo de dashboard", list(dashboard_levels), key="dashboard_type")
    st.info(f"**{dashboard_type}**  \n\n{dashboard_levels[dashboard_type]}")

    history = cargar_series_nacionales()
    common_min, common_max = 2008, 2024
    indicator_options = ["Parque automotor", "Accidentes", "Personas heridas", "Personas muertas", "Infracciones", "Vehículos robados", "Autopartes robadas"]
    department_options = list(DEPARTAMENTO_LABELS.values())

    with st.container(border=True):
        st.markdown("### Filtros de la vista")
        filter_cols = st.columns([1.15, 1.5, 1.4, 1.4])
        year_range = filter_cols[0].slider(
            "Años comunes", common_min, common_max, (common_min, common_max), key="dashboard_years"
        )
        if dashboard_type.startswith("Gerencial"):
            selected_indicators = filter_cols[1].multiselect(
                "Indicadores nacionales", [x for x in indicator_options if x in history],
                default=[x for x in ["Parque automotor", "Accidentes", "Personas heridas", "Personas muertas"] if x in history],
                key="dashboard_indicators_gerencial",
            )
            selected_departments = department_options
            main_indicator = None
        elif dashboard_type.startswith("Semigerencial"):
            main_indicator = filter_cols[1].selectbox("Indicador a comparar", indicator_options, key="dashboard_indicator_semi")
            selected_departments = filter_cols[2].multiselect(
                "Departamentos", department_options, default=department_options,
                key="dashboard_departments_semi",
            )
            selected_indicators = [main_indicator]
        else:
            main_indicator = filter_cols[1].selectbox("Indicador operativo", indicator_options, key="dashboard_indicator_base")
            selected_departments = [filter_cols[2].selectbox("Departamento", department_options, key="dashboard_department_base")]
            selected_indicators = [main_indicator]
        filter_cols[3].markdown("**Periodo activo**")
        filter_cols[3].write(f"{year_range[0]}–{year_range[1]}")

    if dashboard_type.startswith("Gerencial"):
        st.markdown("## Resumen nacional")
        st.caption("Lectura para decisiones generales. Los indicadores conservan unidades distintas y por eso se muestran en paneles separados.")
        selected_series = {
            name: data[data["anio"].between(year_range[0], year_range[1])].copy()
            for name, data in history.items() if name in selected_indicators
        }
        cards = st.columns(max(1, min(len(selected_series), 4)))
        for col, (name, data) in zip(cards, selected_series.items()):
            if not data.empty:
                last = data.sort_values("anio").iloc[-1]
                col.metric(name, f"{last['valor']:,.0f}", f"año {int(last['anio'])}")
        chart_cols = st.columns(2)
        for i, (name, data) in enumerate(selected_series.items()):
            with chart_cols[i % 2]:
                st.markdown(f"**{name} · tendencia nacional**")
                data["serie"] = name
                graficar_tendencia(data, "valor", name)
        if selected_series:
            idx = indice_series(history, start_year=year_range[0])
            idx = idx[(idx["serie"].isin(selected_indicators)) & idx["anio"].between(year_range[0], year_range[1])]
            st.markdown("**Tendencias comparadas · primer año seleccionado = 100**")
            grafico_indice(idx, 350)
        st.caption("Los promedios y conteos nacionales ayudan a ver dirección y escala. Para priorizar zonas concretas, cambia a la vista semigerencial.")

    elif dashboard_type.startswith("Semigerencial"):
        st.markdown(f"## Comparación departamental · {main_indicator}")
        department_series = cargar_serie_departamental(main_indicator)
        department_series = department_series[
            department_series["anio"].between(year_range[0], year_range[1])
            & department_series["departamento"].isin(selected_departments)
        ]
        if department_series.empty:
            st.warning("No hay registros para esa combinación de indicador, periodo y departamentos.")
        else:
            latest_year = int(department_series["anio"].max())
            latest = department_series[department_series["anio"] == latest_year].sort_values("valor", ascending=False)
            max_val = float(latest["valor"].max())
            avg_val = float(latest["valor"].mean())
            c1, c2, c3 = st.columns(3)
            c1.metric("Año comparado", latest_year)
            c2.metric("Valor departamental más alto", f"{max_val:,.0f}")
            c3.metric("Promedio de selección", f"{avg_val:,.0f}")

            trend_col, rank_col = st.columns([1.2, 1])
            with trend_col:
                st.markdown("**Evolución por departamento**")
                department_series["serie"] = department_series["departamento"]
                graficar_tendencia(department_series, "valor", main_indicator, "serie")
            with rank_col:
                st.markdown(f"**Ranking · {latest_year}**")
                graficar_barras(latest, "departamento", "valor", main_indicator)
            st.markdown("**Mapa de intensidad · departamento × año**")
            heatmap = alt.Chart(department_series).mark_rect(cornerRadius=3, stroke="white", strokeWidth=2).encode(
                x=alt.X("anio:O", title="Año", axis=alt.Axis(labelAngle=0)),
                y=alt.Y("departamento:N", sort=selected_departments, title=None),
                color=alt.Color("valor:Q", title=main_indicator, scale=alt.Scale(scheme="tealblues")),
                tooltip=["departamento:N", "anio:O", alt.Tooltip("valor:Q", title=main_indicator, format=",")],
            ).properties(height=max(260, 25 * len(selected_departments)))
            st.altair_chart(heatmap, use_container_width=True)

    else:
        selected_department = selected_departments[0]
        st.markdown(f"## Seguimiento operativo · {selected_department}")
        st.caption("La fuente permite bajar hasta departamento, tipo de accidente y categoría publicada. No incluye sucursales ni unidades municipales adicionales.")
        if main_indicator == "Accidentes":
            detail = cargar_clases_accidente(selected_department, year_range)
            categories = sorted(detail["categoria_objetivo"].dropna().astype(str).unique()) if not detail.empty else []
            category_filter = st.selectbox("Clase de accidente", ["Todas las clases"] + categories, key="dashboard_accident_class")
            selected_detail = detail if category_filter == "Todas las clases" else detail[detail["categoria_objetivo"] == category_filter]
            if selected_detail.empty:
                st.warning("No hay datos de accidentes para ese filtro.")
            else:
                trend = selected_detail.groupby("anio", as_index=False)["valor"].sum()
                trend["serie"] = category_filter if category_filter != "Todas las clases" else "Total de clases"
                latest_year = int(trend["anio"].max())
                latest_total = float(trend.loc[trend["anio"] == latest_year, "valor"].sum())
                c1, c2 = st.columns(2)
                c1.metric("Registros en el año más reciente", f"{latest_total:,.0f}")
                c2.metric("Año más reciente", latest_year)
                st.markdown("**Tendencia del indicador o clase elegida**")
                graficar_tendencia(trend, "valor", "Accidentes")
                if category_filter == "Todas las clases":
                    latest_classes = selected_detail[selected_detail["anio"] == latest_year].groupby(
                        "categoria_objetivo", as_index=False
                    )["valor"].sum().nlargest(10, "valor")
                    st.markdown(f"**Clases registradas · {latest_year}**")
                    graficar_barras(latest_classes, "categoria_objetivo", "valor", "Accidentes")
        else:
            department_series = cargar_serie_departamental(main_indicator)
            department_series = department_series[
                (department_series["departamento"] == selected_department)
                & department_series["anio"].between(year_range[0], year_range[1])
            ].copy()
            if department_series.empty:
                st.warning("No hay registros para ese indicador, departamento y periodo.")
            else:
                latest = department_series.sort_values("anio").iloc[-1]
                c1, c2 = st.columns(2)
                c1.metric(f"{main_indicator} · {int(latest.anio)}", f"{latest.valor:,.0f}")
                c2.metric("Observaciones del periodo", len(department_series))
                department_series["serie"] = selected_department
                st.markdown("**Evolución anual del departamento**")
                graficar_tendencia(department_series, "valor", main_indicator)
                st.dataframe(department_series.sort_values("anio", ascending=False), use_container_width=True, hide_index=True)

    st.divider()
    st.caption("Filtros activos cambian con el nivel de decisión. Para ver el tablero completo, deja el periodo entero, todos los departamentos y selecciona el nivel gerencial.")

else:
    titulo_principal("Conclusiones del proyecto")
    history = cargar_series_nacionales()
    park_change = comparar_extremos(history.get("Parque automotor", pd.DataFrame()), 2003, 2024)
    accident_change = comparar_extremos(history.get("Accidentes", pd.DataFrame()), 2008, 2024)
    injury_change = comparar_extremos(history.get("Personas heridas", pd.DataFrame()), 2008, 2024)
    death_change = comparar_extremos(history.get("Personas muertas", pd.DataFrame()), 2008, 2024)

    st.markdown(
        "<section class='hero'><div class='hero-kicker'>Cierre de la presentación</div>"
        "<h1>¿Qué aprendimos de los datos?</h1>"
        "<p>La evidencia permite describir cómo evolucionan el parque automotor y los indicadores viales, "
        "comparar territorios y plantear escenarios. Su interpretación debe considerar la cobertura y las "
        "limitaciones de los registros administrativos.</p></section>",
        unsafe_allow_html=True,
    )

    st.markdown("### Cambios observados en las series disponibles")
    conclusion_cards = st.columns(4)
    for col, label, change in zip(
        conclusion_cards,
        ["Parque automotor", "Accidentes", "Personas heridas", "Personas muertas"],
        [park_change, accident_change, injury_change, death_change],
    ):
        if change:
            pct = (change[1] / change[0] - 1) * 100 if change[0] else float("nan")
            col.metric(label, f"{change[1]:,.0f}", f"{pct:+.1f}% · {change[2]}–{change[3]}")
        else:
            col.metric(label, "Sin serie disponible")

    conclusion_cols = st.columns(3)
    with conclusion_cols[0], st.container(border=True):
        st.markdown("### 1 · Los registros se pueden integrar")
        st.write("La organización de los cuadros en CSV facilita consultar tendencias y desgloses por año, departamento e indicador, conservando la referencia a los datos de origen.")
    with conclusion_cols[1], st.container(border=True):
        st.markdown("### 2 · Los indicadores deben leerse por separado")
        st.write("Accidentes, lesiones y muertes describen dimensiones distintas. Sus conteos pueden presentar trayectorias diferentes y conviene analizarlos junto con las características territoriales.")
    with conclusion_cols[2], st.container(border=True):
        st.markdown("### 3 · Los modelos orientan la exploración")
        st.write("Las regresiones y proyecciones resumen patrones históricos; no prueban que el aumento del parque cause cambios en los hechos de tránsito.")

    st.subheader("Alcance y próximos pasos")
    st.info("Las fuentes no miden kilómetros recorridos, horas de circulación, flujo vial ni condiciones de la infraestructura. Las proyecciones 2025–2030 son escenarios exploratorios. Para fortalecer el análisis se recomienda ampliar las series, revisar cambios de registro e incorporar variables de exposición al tránsito.")
    st.caption("Los cambios porcentuales se calculan con el primer y último año disponible dentro del periodo indicado; las coberturas pueden variar entre indicadores.")
