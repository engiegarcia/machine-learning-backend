"""Rezagos, gradiente descendiente, agrupamiento, métricas y pronóstico."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml import caracteristicas as car
from ml import modelos, pronostico
from ml.agrupamiento import (
    dbscan_atipicos,
    jerarquico_distritos,
    kmeans_distritos,
    proyeccion_pca,
    rodilla,
)
from ml.corridas import comparar_errores
from ml.gradiente import GDRegressor, ecuacion_normal


@pytest.fixture()
def pn(panel_sintetico):
    p = car.ordenar(panel_sintetico)
    km = kmeans_distritos(p, ks=range(2, 4))
    return car.agregar_rezagos(p.merge(km.grupo, left_on="UBIGEO", right_index=True))


def test_rezagos_y_objetivo_de_la_corrida_2(pn):
    d = pn[pn["UBIGEO"] == "200101"].reset_index(drop=True)
    assert d.loc[13, "lag1"] == d.loc[12, "y"]
    assert d.loc[13, "lag12"] == d.loc[1, "y"]
    assert d.loc[13, "dl"] == pytest.approx(np.log(d.loc[13, "y"] / d.loc[12, "y"]))
    assert d.loc[13, "dl_seas"] == pytest.approx(np.log(d.loc[1, "y"] / d.loc[0, "y"]))
    assert d.loc[13, "dias_ratio"] == pytest.approx(d.loc[13, "dias"] / d.loc[12, "dias"])
    assert pd.isna(d.loc[0, "lag1"])
    sup = car.supervisado(pn)
    assert len(sup) == 4 * (26 - 13)


def test_a_kwh():
    filas = pd.DataFrame({"lag1": [100.0, 50.0]})
    assert car.a_kwh(1, np.array([1.0, 2.0]), filas).tolist() == [1.0, 2.0]
    np.testing.assert_allclose(car.a_kwh(2, np.log([1.1, 0.9]), filas), [110.0, 45.0])


def test_gradiente_converge_a_la_ecuacion_normal():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, 3))
    y = 2.0 + x @ np.array([1.5, -0.7, 0.3]) + rng.normal(0, 0.1, 300)
    theta = ecuacion_normal(x, y)
    gd = GDRegressor(lr=0.1, epochs=2000).fit(x, y)
    np.testing.assert_allclose(gd.theta, theta, atol=1e-6)
    assert gd.costo[0] > gd.costo[-1] and not gd.diverge
    np.testing.assert_allclose(gd.predict(x[:2]), np.c_[np.ones(2), x[:2]] @ theta, atol=1e-6)


def test_gradiente_diverge_con_tasa_alta():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(100, 2)) * 10
    gd = GDRegressor(lr=1.0, epochs=500).fit(x, x[:, 0])
    assert gd.diverge and len(gd.costo) < 500


def test_rodilla():
    curva = np.array([0, 0.1, 0.2, 0.3, 0.4, 2.0, 5.0, 9.0])
    assert rodilla(curva) == pytest.approx(0.4)


def test_kmeans_separa_niveles(panel_sintetico):
    km = kmeans_distritos(car.ordenar(panel_sintetico), ks=range(2, 4))
    assert km.k == 2
    assert km.grupo["200201"] == km.grupo["200202"] == 1  # menor consumo → grupo 1
    assert km.grupo["200101"] == km.grupo["200104"] == 2


def test_pca_ordena_los_grupos_por_consumo(panel_sintetico):
    km = kmeans_distritos(car.ordenar(panel_sintetico), ks=range(2, 4))
    pc = proyeccion_pca(km)
    assert len(pc["varianza"]) == 2 and sum(pc["varianza"]) <= 1 + 1e-9
    assert set(pc["puntos"]) == set(km.perfiles.index)
    # La componente 1 crece con el consumo: el grupo de mayor consumo queda a la derecha.
    assert pc["centroides"][2][0] > pc["centroides"][1][0]
    x1 = [pc["puntos"][u][0] for u in km.grupo.index if km.grupo[u] == 1]
    assert pc["centroides"][1][0] == pytest.approx(np.mean(x1))


def test_jerarquico_coincide_con_kmeans_en_niveles_separados(panel_sintetico):
    km = kmeans_distritos(car.ordenar(panel_sintetico), ks=range(2, 4))
    j = jerarquico_distritos(km, ks=range(2, 4))
    assert j["ari"] == pytest.approx(1.0)
    assert j["grupo"] == {u: int(g) for u, g in km.grupo.items()}
    assert sorted(j["dendrograma"]["hojas"]) == sorted(km.perfiles.index)


def test_comparar_errores_con_bootstrap_por_grupo():
    grupos = np.repeat(np.arange(20), 5)
    base = np.ones(100)
    err = {"A": base, "peor": base + 1, "igual": base.copy()}
    c = comparar_errores(err, "A", grupos, repeticiones=200)
    assert c["peor"]["diferencia"] == pytest.approx(-1) and c["peor"]["p_menor"] == 1
    assert c["igual"]["ic_inferior"] == c["igual"]["ic_superior"] == 0


@pytest.mark.parametrize("nombre", list(modelos.REJILLAS))
def test_cada_modelo_se_crea_con_parametros_elegidos(nombre):
    rejilla = modelos.REJILLAS[nombre][1]
    params = {modelos.nombre_parametro(k): v[0] for k, v in rejilla.items()}
    m = modelos.crear(nombre, params)
    real = m.regressor.get_params() if hasattr(m, "regressor") else m.get_params()
    for k, v in params.items():
        assert real[k] == v


def test_dbscan_marca_un_mes_anomalo(pn):
    pn = pn.copy()
    i = pn.index[(pn["UBIGEO"] == "200201") & (pn["PERIODO"] == "202506")][0]
    pn.loc[i, "y"] *= 3
    pn = car.agregar_rezagos(pn)
    db = dbscan_atipicos(pn)
    assert db.min_samples == 6
    assert ("200201", "202506") in set(zip(db.ruido["UBIGEO"], db.ruido["PERIODO"], strict=True))


def test_metricas_e_ingenuos():
    m = modelos.metricas(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0]))
    assert m["MAE"] == pytest.approx(2 / 3) and m["RMSE"] == pytest.approx(np.sqrt(4 / 3))
    te = pd.DataFrame(
        {"y": [10.0, 20.0], "lag1": [10.0, 18.0], "lag12": [9.0, 19.0], "lag13": [9.0, 19.0]}
    )
    ing = modelos.ingenuos(te)
    assert ing["Ingenuo (mes anterior)"]["test"]["MAE"] == pytest.approx(1.0)
    assert ing["Ingenuo estacional ajustado"]["test"]["MAE"] == pytest.approx(1.0)


def test_pronostico_del_mes_siguiente(pn):
    sup = car.supervisado(pn)
    modelo = pronostico.entrenar(sup, {"n_estimators": 10, "min_samples_leaf": 3}, n_jobs=1)
    svr = pronostico.entrenar(sup, {"C": 1, "epsilon": 0.1}, nombre="SVR")
    assert len(pronostico.pronosticar(svr, pronostico.filas_siguiente(pn))) == 4
    x = pronostico.filas_siguiente(pn, {"200101": 31.0})
    ult = pn[pn["UBIGEO"] == "200101"].iloc[-1]
    assert x.loc["200101", "periodo"] == "202603" and x.loc["200101", "mes"] == 3
    assert x.loc["200101", "dias_ratio"] == pytest.approx(31.0 / ult["dias"])
    assert x.loc["200104", "dias_ratio"] == pytest.approx(1.0)
    res = {p.ubigeo: p for p in pronostico.pronosticar(modelo, x)}
    assert set(res) == {"200101", "200104", "200201", "200202"}
    p = res["200101"]
    assert p.consumo == pytest.approx(p.ultimo_consumo * (1 + p.variacion))
    assert 0.5 < p.consumo / p.ultimo_consumo < 1.5


def test_explicacion_del_pronostico(pn):
    svr = pronostico.entrenar(car.supervisado(pn), {"C": 1, "epsilon": 0.1}, nombre="SVR")
    x = pronostico.filas_siguiente(pn, {"200101": 31.0}).loc[["200101"]]
    serie = pn[pn["UBIGEO"] == "200101"]
    e = pronostico.explicar(svr, serie, x)
    en = {v.variable: v for v in e.entradas}
    assert [v.variable for v in e.entradas] == car.entradas(2)
    # Cada entrada numérica se recalcula a partir de los datos del distrito que declara.
    (_, a), (_, b) = en["dl_prev"].origen
    assert en["dl_prev"].valor == pytest.approx(np.log(b / a))
    assert [p for p, _ in en["dl_prev"].origen] == ["202601", "202602"]
    (p0, a), (p1, b) = en["dl_seas"].origen
    assert (p0, p1) == ("202502", "202503")
    assert en["dl_seas"].valor == pytest.approx(np.log(b / a))
    (_, d0), (p1, d1) = en["dias_ratio"].origen
    assert p1 == "202603" and d1 == 31.0 and en["dias_ratio"].valor == pytest.approx(31.0 / d0)
    assert en["log_n"].valor == pytest.approx(np.log(en["log_n"].origen[0][1]))
    assert en["mes"].categorica and en["mes"].valor == 3 and en["mes"].origen == []
    assert en["PROV_N"].valor == "PIURA" and isinstance(en["grupo"].valor, int)
    # La salida es la del modelo: el pronóstico en kWh es el último consumo × exp(salida).
    p = pronostico.pronosticar(svr, x)[0]
    assert p.consumo == pytest.approx(p.ultimo_consumo * np.exp(e.salida))
    with pytest.raises(ValueError):
        pronostico.explicar(svr, serie, pronostico.filas_siguiente(pn))


@pytest.mark.parametrize(
    ("p", "s"), [("202610", "202611"), ("202612", "202701"), ("202501", "202502")]
)
def test_siguiente_periodo(p, s):
    assert pronostico.siguiente_periodo(p) == s
