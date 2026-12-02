# Tránsito y parque automotor en Bolivia

Aplicación de ciencia de datos para analizar el crecimiento del parque automotor y su relación temporal y territorial con accidentes, víctimas, infracciones y robos registrados por el Instituto Nacional de Estadística (INE).

## Qué incluye

- Dashboard Streamlit con seis vistas: **Inicio**, **Preparación y calidad**, **Explorar CSV**, **Modelos**, **Storytelling** (STAR, Pixar y viaje del héroe) y **Dashboard ejecutivo**.
- En el dashboard ejecutivo se puede elegir nivel **gerencial**, **semigerencial** o **nivel base por departamento**. Las fuentes no tienen datos por sucursal.
- Ocho CSV limpios, en `datasets_regresion_transito/`, conservando categorías, niveles de agregación y referencias al Excel de origen.
- Notebook de entrenamiento y modelos guardados en `modelos_entrenados/`.
- Pronósticos 2025–2030 generados por `pronosticar_modelos_2025_2030.py`.

## Instalación con Conda (recomendado)

Instala Miniconda o Anaconda y, desde una terminal situada en la carpeta del repositorio, ejecuta:

```powershell
conda env create -f environment.yml
conda activate transito-bolivia
streamlit run app.py
```

Abre la URL local que Streamlit muestre en la terminal (normalmente `http://localhost:8501`).

## Instalación con pip

También puedes crear un entorno virtual e instalar las dependencias:

```powershell
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements_streamlit.txt
streamlit run app.py
```

## Entrenar y generar pronósticos

Abre `entrenamiento_modelos_transito_v2.ipynb` desde la carpeta raíz del repositorio con JupyterLab. Ejecuta las celdas en orden para regenerar los artefactos y la validación. La última celda produce los pronósticos 2025–2030.

También se pueden regenerar los pronósticos con los artefactos guardados:

```powershell
python pronosticar_modelos_2025_2030.py
```

La app lee los datos desde `datasets_regresion_transito/` y los modelos desde `modelos_entrenados/`.

## Lectura de los datos y límites

Los cuadros presentan totales nacionales, totales departamentales y desgloses. No se deben sumar simultáneamente totales y componentes. Los vacíos indican datos no publicados o no aplicables y no se interpretan como cero. Las tablas de parque automotor son desgloses alternativos, no conjuntos aditivos.

Las regresiones y escenarios describen asociaciones históricas; no prueban que el tamaño del parque cause accidentes. Las fuentes no incluyen kilómetros recorridos, exposición individual, condiciones de vía ni intensidad de fiscalización. Los pronósticos son exploratorios y aumentan en incertidumbre hacia 2030.

## Fuente

Instituto Nacional de Estadística de Bolivia (INE), cuadros estadísticos compartidos para este proyecto. Se conservan nombres originales, filas de origen y nivel de registro en los CSV detallados.
