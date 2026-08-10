# ph-clarification-modeling

Código fuente del análisis de segmentación de regímenes operativos y modelamiento
predictivo de pH en el proceso de clarificación de jugo (encalado), desarrollado
como parte de una tesis doctoral en Energética (UNI).

## Contenido

- `PH_REGIMES_MODELADO.py` (`ph_regimes_v5.py`) — pipeline completo de análisis en cuatro actos:
  1. **Exploración (EX)** — distribución de los datos.
  2. **Dinámica (DY)** — comportamiento temporal del proceso, selección de lags.
  3. **Modelado (ML)** — modelos predictivos de pH y su horizonte operacional para MPC.
  4. **Evidencia (EV)** — validación de causalidad y robustez de resultados.

## Uso

```bash
python PH_REGIMES_MODELADO.py PH1.xlsx
python PH_REGIMES_MODELADO.py PH1.xlsx --lags 7 --bootstrap_iter 1000
python PH_REGIMES_MODELADO.py PH1.xlsx --lags 0     # demuestra colapso sin lags
python PH_REGIMES_MODELADO.py PH1.xlsx --max_horizon 30  # horizonte MPC máximo
```

Genera figuras y tablas de resultados en `resultados/figuras/` y `resultados/tablas/`.

- `ANALISIS_L6_ZIVOT_ANDREWS.py` — test de quiebre estructural (Zivot-Andrews)
  sobre la serie de pH en régimen OPERACION, para resolver la discrepancia
  entre los tests ADF y KPSS de estacionariedad reportada en la tesis (L6).
  Reutiliza `load_data`/`detect_regimes` de `PH_REGIMES_MODELADO.py` para
  reconstruir exactamente la misma serie.

  ```bash
  python ANALISIS_L6_ZIVOT_ANDREWS.py PH1.xlsx
  ```

## Datos

Este repositorio contiene únicamente el código de análisis. Los datos operativos
del ingenio piloto utilizados en la tesis son confidenciales y no se incluyen.

## Contexto

Desarrollado en el marco de una tesis del Doctorado en Energética, Universidad
Nacional de Ingeniería (UNI), Perú.

## Requisitos

Ver `requirements.txt`.
