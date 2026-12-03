"""Esquemas Pydantic de las respuestas de la API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    detail: str
    error_code: str
    errors: list[dict[str, str]] | None = None


class Fuente(BaseModel):
    conjunto: str
    publicador: str
    licencia: str
    url: str


class PasoFiltrado(BaseModel):
    paso: str
    registros: int


class ResumenResponse(BaseModel):
    """Datos, preprocesamiento y modelo adoptado."""

    fuente: Fuente
    periodos: list[str]
    registros_descargados: int
    filtrado: list[PasoFiltrado]
    recibos_activos_limpios: int
    proporcion_recibos_cero: float
    limites_tukey_kwh: dict[str, float]
    distritos: int
    celdas: int
    modelo_adoptado: str
    mae_modelo: float
    mae_ingenuo: float
    mejora_frente_ingenuo: float


class Distrito(BaseModel):
    ubigeo: str = Field(examples=["200101"])
    distrito: str
    provincia: str
    departamento: str
    grupo: int = Field(description="Grupo k-means (1 = menor consumo)")
    ultimo_periodo: str
    ultimo_consumo: float = Field(description="kWh por suministro activo en el último mes")
    suministros: int


class PuntoSerie(BaseModel):
    periodo: str
    consumo: float | None
    mediana: float | None
    suministros: int
    activos: int | None
    proporcion_cero: float
    dias: float
    atipico: bool = Field(description="Ruido según DBSCAN")


class PuntoPrueba(BaseModel):
    periodo: str
    real: float
    pronostico: float
    ingenuo: float


class ValorOrigen(BaseModel):
    periodo: str
    valor: float


class EntradaModelo(BaseModel):
    variable: str = Field(examples=["dias_ratio"])
    categorica: bool
    valor: int | float | str = Field(
        description="Valor que recibe el modelo, antes de estandarizar (numéricas) o codificar "
        "one-hot (categóricas)"
    )
    origen: list[ValorOrigen] = Field(
        description="Datos del distrito de los que se calcula: kWh por suministro activo, días "
        "facturados, suministros o proporción de recibos en cero (vacío en las categóricas)"
    )
    importancia: float | None = Field(
        description="Aumento del MAE (kWh) al permutar la variable en la prueba temporal 2026"
    )


class EntrenamientoModelo(BaseModel):
    filas: int = Field(description="Distrito-meses con todos los rezagos")
    distritos: int
    desde: str
    hasta: str


class PruebaModelo(BaseModel):
    """Prueba temporal 2026 (corrida 2, esquema B): entrenado hasta 2025, evaluado en 2026."""

    entrenamiento_filas: int
    entrenamiento_desde: str
    entrenamiento_hasta: str
    filas: int
    desde: str
    hasta: str
    mae_modelo: float
    mae_ingenuo: float
    mae_distrito: float | None
    mae_ingenuo_distrito: float | None
    meses_distrito: int


class Explicacion(BaseModel):
    """Cómo obtiene el modelo el pronóstico de un distrito."""

    modelo: str
    hiperparametros: dict[str, int | float | str]
    objetivo: str = Field(description="Lo que predice el modelo")
    entradas: list[EntradaModelo]
    salida: float = Field(
        description="Salida del modelo: ln(consumo del mes / consumo del último mes)"
    )
    factor: float = Field(description="exp(salida); consumo = último consumo × factor")
    entrenamiento: EntrenamientoModelo
    prueba: PruebaModelo


class PronosticoResponse(BaseModel):
    ubigeo: str
    distrito: str
    periodo: str
    ultimo_periodo: str
    ultimo_consumo: float
    consumo: float = Field(description="kWh por suministro activo pronosticados")
    variacion: float = Field(description="Variación relativa frente al último mes")
    dias_ultimo: float
    dias_supuestos: float
    supuestos: list[str]
    explicacion: Explicacion | None = Field(
        default=None,
        description="Entradas y salida del modelo (solo en el pronóstico de un distrito)",
    )


class DistritoDetalle(Distrito):
    serie: list[PuntoSerie]
    prueba_2026: list[PuntoPrueba]
    pronostico: PronosticoResponse


class Grupo(BaseModel):
    grupo: int
    n_distritos: int
    consumo_medio: float
    perfil: list[float] = Field(description="kWh medios de enero a diciembre (2024-2025)")
    max_mes: int
    min_mes: int
    amplitud: float
    suministros_dic2025: int
    distritos: list[str]
    provincias: dict[str, int]


class PuntoPCA(BaseModel):
    ubigeo: str
    distrito: str
    provincia: str
    grupo: int
    x: float = Field(description="Componente principal 1")
    y: float = Field(description="Componente principal 2")


class CentroidePCA(BaseModel):
    grupo: int
    x: float
    y: float


class ProyeccionPCA(BaseModel):
    varianza: list[float] = Field(description="Proporción de varianza de cada componente")
    puntos: list[PuntoPCA]
    centroides: list[CentroidePCA]


class Dendrograma(BaseModel):
    icoord: list[list[float]] = Field(description="Coordenadas x de cada unión (4 puntos)")
    dcoord: list[list[float]] = Field(description="Alturas de cada unión (4 puntos)")
    hojas: list[str] = Field(description="Ubigeos en el orden de las hojas")
    nombres: list[str] = Field(description="Distrito de cada hoja")


class Jerarquico(BaseModel):
    k: int
    silueta: dict[int, float]
    k_silueta: int = Field(description="k con la mayor silueta media")
    ari: float = Field(description="Índice de Rand ajustado frente a k-means")
    coincidencias: dict[int, dict[int, int]] = Field(
        description="Distritos por grupo de k-means (fila) y grupo jerárquico (columna)"
    )
    grupo: dict[str, int]
    altura_corte: float
    dendrograma: Dendrograma


class GruposResponse(BaseModel):
    k: int
    silueta: dict[int, float]
    codo: dict[int, float]
    grupos: list[Grupo]
    pca: ProyeccionPCA
    jerarquico: Jerarquico


class Atipico(BaseModel):
    ubigeo: str
    distrito: str
    provincia: str
    periodo: str
    y: float
    lag1: float
    lag12: float
    var_mes: float
    var_anio: float
    n_act: int
    grupo: int


class PuntoDBSCAN(BaseModel):
    ubigeo: str
    distrito: str
    periodo: str
    log_mes: float = Field(description="ln(y / y del mes anterior)")
    log_anio: float = Field(description="ln(y / y del mismo mes del año anterior)")
    ruido: bool


class AtipicosResponse(BaseModel):
    eps: float
    min_samples: int
    evaluados: int
    clusters: int
    atipicos: list[Atipico]
    por_periodo: dict[str, int]
    kdist: list[float] = Field(description="Distancia al min_samples-ésimo vecino, ordenada")
    puntos: list[PuntoDBSCAN]


class Metrica(BaseModel):
    modelo: str
    MAE: float
    RMSE: float
    R2: float
    params: dict[str, Any] | None = None


class Corrida(BaseModel):
    corrida: int
    esquema: str
    descripcion: str
    entrenamiento: int
    prueba: int
    prueba_metricas: list[Metrica]
    validacion_cruzada: list[Metrica]
    gradiente: dict[str, Any]


class PuntoDispersion(BaseModel):
    ubigeo: str
    distrito: str
    periodo: str
    grupo: int
    real: float
    pronostico: float


class ComparacionAdoptado(BaseModel):
    modelo: str
    diferencia: float = Field(description="MAE del adoptado menos MAE del modelo (kWh)")
    ic_inferior: float
    ic_superior: float
    p_menor: float = Field(description="Proporción de réplicas en que el adoptado tiene menor MAE")


class ModelosResponse(BaseModel):
    corridas: list[Corrida]
    adoptado: str
    importancia: list[dict[str, Any]]
    mae_por_grupo: dict[int, dict[str, float]]
    mae_por_periodo: dict[str, dict[str, float]]
    mape: dict[str, float]
    real_vs_pronostico: list[PuntoDispersion] = Field(
        description="Prueba temporal 2026 del modelo adoptado (corrida 2)"
    )
    comparacion_adoptado: list[ComparacionAdoptado] = Field(
        description="Bootstrap por distrito de la diferencia de MAE en la prueba 2026"
    )


class FilaPrediccion(BaseModel):
    ubigeo: str
    distrito: str
    periodo: str
    grupo: int
    real: float
    ingenuo: float = Field(description="Pronóstico ingenuo: consumo del mes anterior")


class PrediccionesResponse(BaseModel):
    """Pronósticos de la prueba temporal 2026 (corrida 2) de todos los modelos."""

    modelos: list[str] = Field(description="Modelos de menor a mayor MAE")
    filas: list[FilaPrediccion]
    predicciones: dict[str, list[float]] = Field(
        description="Pronóstico de cada modelo, en el orden de ``filas`` (kWh)"
    )


class PuntoRegional(BaseModel):
    periodo: str
    media: float
    mediana: float
    recibos_activos: int
    gwh: float
    pronostico: float | None = None
    ingenuo: float | None = None


class RegionalResponse(BaseModel):
    serie: list[PuntoRegional]
