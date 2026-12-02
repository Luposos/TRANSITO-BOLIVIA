# Tránsito y parque automotor en Bolivia

Dashboard Streamlit para analizar los cuadros del INE sobre parque automotor, accidentes, víctimas, infracciones y robos. La navegación incluye Inicio, Preparación y calidad, Explorar CSV, Modelos, Storytelling (STAR/Pixar/viaje del héroe) y Dashboard ejecutivo.

El dashboard ejecutivo permite elegir tres niveles de decisión:

- **Gerencial:** indicadores y tendencias nacionales.
- **Semigerencial:** comparación entre departamentos, con selección múltiple de departamentos e indicador.
- **Nivel base:** seguimiento por departamento, indicador y, para accidentes, clase de accidente. La fuente disponible no contiene registros por sucursal.

Los filtros incluyen periodo, indicador, departamento y clase de accidente, según el nivel seleccionado.

```powershell
conda activate transito-bolivia
cd /d D:\CIENCIADEDATOS
streamlit run app.py
```

La app busca los CSV junto a `app.py` y los modelos en `modelos_entrenados/`. Los cuadros pueden contener totales y desgloses; no se deben sumar en conjunto. Los registros de accidentes/víctimas cuentan hechos, pero no miden kilómetros recorridos ni exposición individual, por lo que no permiten concluir causalidad.
