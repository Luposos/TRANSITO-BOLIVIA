from pathlib import Path

import joblib
import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR
if not (DATA_DIR / "01_modelo_accidentes_detallado.csv").exists():
    DATA_DIR = PROJECT_DIR / "datasets_regresion_transito"
MODEL_DIR = PROJECT_DIR / "modelos_entrenados"
YEARS = range(2025, 2031)


def _load_csv(name):
    return pd.read_csv(DATA_DIR / name, encoding="utf-8-sig", low_memory=False)


def _repair_fleet_projection():
    """Make projected fleet stock cumulative and non-decreasing by department."""
    history = pd.read_csv(MODEL_DIR / "datos_crecimiento_parque_departamento.csv", encoding="utf-8-sig")
    history["anio"] = pd.to_numeric(history["anio"], errors="coerce")
    history["parque_automotor"] = pd.to_numeric(history["parque_automotor"], errors="coerce")
    history = history.dropna(subset=["anio", "parque_automotor"]).sort_values(["departamento", "anio"])
    history["aumento_real"] = history.groupby("departamento")["parque_automotor"].diff()
    forecast_path = MODEL_DIR / "pronostico_crecimiento_parque_2025_2030.csv"
    forecast = pd.read_csv(forecast_path, encoding="utf-8-sig")
    forecast = forecast[forecast["departamento"] != "Bolivia"].copy()
    forecast["anio"] = pd.to_numeric(forecast["anio"], errors="coerce").astype(int)
    forecast["crecimiento_estimado_vehiculos"] = pd.to_numeric(forecast["crecimiento_estimado_vehiculos"], errors="coerce")

    updated = []
    for department, future in forecast.groupby("departamento", sort=True):
        past = history[history["departamento"] == department].sort_values("anio")
        last = past[past["anio"] <= 2024]
        if last.empty:
            continue
        previous_stock = float(last.iloc[-1]["parque_automotor"])
        recent_increases = past[past["anio"].between(2019, 2024)]["aumento_real"]
        recent_increases = recent_increases[recent_increases > 0]
        historical_floor = float(recent_increases.median()) if not recent_increases.empty else 1.0
        for row in future.sort_values("anio").itertuples(index=False):
            increase = float(row.crecimiento_estimado_vehiculos)
            # Negative or implausibly small additions are replaced by a recent
            # department-specific historical median; vehicle stock cannot go down
            # in these source tables because scrappage is not measured.
            if increase < 0.5 * historical_floor:
                increase = historical_floor
            increase = max(1.0, increase)
            previous_stock += increase
            updated.append({
                "anio": int(row.anio),
                "departamento": department,
                "parque_automotor_estimado": round(previous_stock),
                "crecimiento_estimado_vehiculos": round(increase),
            })

    repaired = pd.DataFrame(updated)
    national = repaired.groupby("anio", as_index=False).agg(
        parque_automotor_estimado=("parque_automotor_estimado", "sum"),
        crecimiento_estimado_vehiculos=("crecimiento_estimado_vehiculos", "sum"),
    )
    national["departamento"] = "Bolivia"
    repaired = pd.concat([repaired, national[repaired.columns]], ignore_index=True)
    repaired = repaired.sort_values(["anio", "departamento"])
    repaired.to_csv(forecast_path, index=False, encoding="utf-8-sig")
    return repaired


def _forecast_lookup():
    fleet = _repair_fleet_projection()
    fleet = fleet[fleet["departamento"] != "Bolivia"].copy()
    return {
        (row.departamento, int(row.anio)): {
            "parque": float(row.parque_automotor_estimado),
            "aumento": float(row.crecimiento_estimado_vehiculos),
        }
        for row in fleet.itertuples(index=False)
    }


def _forecast_target(name, data, model, categories, model_name):
    outputs = []
    if data.empty:
        return outputs
    data = data.copy()
    data["anio"] = pd.to_numeric(data["anio"], errors="coerce")
    data["valor_objetivo"] = pd.to_numeric(data["valor_objetivo"], errors="coerce")
    data = data.dropna(subset=["anio", "valor_objetivo"])
    groups = ["departamento"] + (categories or [])
    model_columns = list(getattr(model, "feature_names_in_", []))
    for keys, series in data.groupby(groups, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        identity = dict(zip(groups, keys))
        department = identity["departamento"]
        previous_rows = series[series["anio"] <= 2024].sort_values("anio")
        if previous_rows.empty or int(previous_rows.iloc[-1]["anio"]) != 2024:
            continue
        # Keep the last observed outcome fixed across the horizon. The original
        # validation is one-step-ahead; recursively feeding estimates back into
        # the same linear model caused compounding declines and zeros.
        last_observed = float(previous_rows.iloc[-1]["valor_objetivo"])
        for year in YEARS:
            exposure = FLEET.get((department, year))
            if exposure is None:
                continue
            features = {
                "anio": year,
                "departamento": department,
                "parque_automotor_departamento": exposure["parque"],
                "aumento_anual_vehiculos": exposure["aumento"],
                "resultado_anterior": last_observed,
            }
            features.update({col: identity[col] for col in categories or []})
            row = {col: features[col] for col in model_columns} if model_columns else features
            raw_prediction = float(model.predict(pd.DataFrame([row]))[0])
            prediction = max(0, round(raw_prediction))
            outputs.append({
                "objetivo": name,
                "anio": year,
                "departamento": department,
                "categoria_objetivo": identity.get("categoria_objetivo", name),
                "prediccion": prediction,
                "parque_automotor_estimado": round(exposure["parque"]),
                "aumento_parque_estimado": round(exposure["aumento"]),
                "modelo": f"{model_name}_sin_realimentacion",
            })
    return outputs


def _forecast_autoparts(data):
    """Use a recent national baseline where both trained regressions failed validation."""
    outputs = []
    data = data.copy()
    data = data[data["departamento"] != "Bolivia"].copy()
    data["anio"] = pd.to_numeric(data["anio"], errors="coerce")
    data["valor_objetivo"] = pd.to_numeric(data["valor_objetivo"], errors="coerce")
    recent = data[data["anio"].between(2021, 2024)]
    annual_totals = recent.groupby("anio")["valor_objetivo"].sum()
    if annual_totals.empty:
        return outputs
    baseline_national = max(0.0, float(annual_totals.median()))
    latest = data[data["anio"] == 2024].groupby("departamento", as_index=False).agg(
        valor=("valor_objetivo", "sum"), stock=("parque_automotor_departamento", "last")
    )
    latest_total = float(latest["valor"].sum())
    latest_stock = float(latest["stock"].sum())
    if latest_total <= 0 or latest_stock <= 0:
        return outputs
    # Smooth tiny department counts while preserving their approximate national shares.
    latest["participacion"] = (latest["valor"] + 1) / (latest_total + len(latest))
    for year in YEARS:
        national_stock = sum(FLEET[(d, year)]["parque"] for d in latest["departamento"] if (d, year) in FLEET)
        national_estimate = baseline_national * national_stock / latest_stock
        for row in latest.itertuples(index=False):
            exposure = FLEET.get((row.departamento, year))
            if exposure is None:
                continue
            estimate = national_estimate * row.participacion
            outputs.append({
                "objetivo": "autopartes_robadas",
                "anio": year,
                "departamento": row.departamento,
                "categoria_objetivo": "autopartes_robadas",
                "prediccion": max(0, round(estimate)),
                "parque_automotor_estimado": round(exposure["parque"]),
                "aumento_parque_estimado": round(exposure["aumento"]),
                "modelo": "mediana_nacional_2021_2024_ajustada_por_parque",
            })
    return outputs


def generate_forecasts():
    global FLEET
    FLEET = _forecast_lookup()
    outputs = []

    accidents = _load_csv("01_modelo_accidentes_detallado.csv")
    accidents = accidents[accidents["nivel_registro"] == "detalle_clase_departamento"]
    outputs += _forecast_target(
        "accidentes_por_clase", accidents,
        joblib.load(MODEL_DIR / "accidentes_por_clase_dinamico_final.joblib"),
        ["categoria_objetivo"], "dinamico",
    )

    safety = _load_csv("02_modelo_seguridad_detallado.csv")
    safety_specs = {
        "infracciones_transito": ("infracciones_transito", "total_departamento"),
        "vehiculos_robados": ("vehiculos_robados", "total_robo_vehiculos"),
    }
    for name, (target, level) in safety_specs.items():
        series = safety[(safety["variable_objetivo"] == target) & (safety["nivel_registro"] == level)]
        # Choose the trained variant with the best temporal validation R².
        metrics = pd.read_csv(MODEL_DIR / "metricas_validacion.csv", encoding="utf-8-sig")
        best = metrics[metrics["objetivo"] == name].sort_values("R2_prueba", ascending=False).iloc[0]
        variant = best["modelo"]
        outputs += _forecast_target(
            name, series, joblib.load(MODEL_DIR / f"{name}_{variant}_final.joblib"), [], variant,
        )

    victims = _load_csv("03_modelo_victimas_detallado.csv")
    victims = victims[victims["nivel_registro"] == "total_departamento"]
    for name in ["personas_heridas", "personas_muertas"]:
        series = victims[victims["variable_objetivo"] == name]
        metrics = pd.read_csv(MODEL_DIR / "metricas_validacion.csv", encoding="utf-8-sig")
        best = metrics[metrics["objetivo"] == name].sort_values("R2_prueba", ascending=False).iloc[0]
        variant = best["modelo"]
        outputs += _forecast_target(
            name, series, joblib.load(MODEL_DIR / f"{name}_{variant}_final.joblib"), [], variant,
        )

    autoparts = safety[(safety["variable_objetivo"] == "autopartes_robadas") &
                       (safety["nivel_registro"] == "total_robo_autopartes")]
    outputs += _forecast_autoparts(autoparts)

    park_growth = pd.read_csv(MODEL_DIR / "pronostico_crecimiento_parque_2025_2030.csv", encoding="utf-8-sig")
    park_growth = park_growth[park_growth["departamento"] != "Bolivia"]
    for row in park_growth.itertuples(index=False):
        outputs.append({
            "objetivo": "crecimiento_parque_automotor",
            "anio": int(row.anio),
            "departamento": row.departamento,
            "categoria_objetivo": "crecimiento_vehiculos",
            "prediccion": max(0, round(float(row.crecimiento_estimado_vehiculos))),
            "parque_automotor_estimado": round(float(row.parque_automotor_estimado)),
            "aumento_parque_estimado": max(0, round(float(row.crecimiento_estimado_vehiculos))),
            "modelo": "crecimiento_lineal_reparado_con_referencia_historica",
        })

    result = pd.DataFrame(outputs).sort_values(["objetivo", "anio", "departamento", "categoria_objetivo"])
    if (result["prediccion"] < 0).any() or (result["aumento_parque_estimado"] < 0).any():
        raise ValueError("Se detectaron valores negativos en conteos o crecimiento del parque.")
    output_path = MODEL_DIR / "pronosticos_modelos_2025_2030.csv"
    result.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"Pronósticos guardados: {len(result):,} filas en {output_path}")
    print(result.groupby(["objetivo", "anio"])["prediccion"].sum().unstack(fill_value=0).to_string())
    return result


if __name__ == "__main__":
    generate_forecasts()
