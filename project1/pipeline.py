"""
Pipeline de Risco de Liquidez: Projeção de Fluxo de Caixa, Volatilidade e Stress Testing

PROJETO DEMONSTRATIVO COM DADOS SINTÉTICOS (nenhum dado real de empresa é usado!).

O que o pipeline faz (e o que cada etapa comprova):
  1. SQL            -> ingestão e engenharia de features (lags / médias móveis) com funções de janela.
  2. Econometria    -> SARIMAX (regressão com erros AR) com variáveis macro como exógenas.
  3. Machine Learning -> Random Forest "puro" e modelo HÍBRIDO (SARIMAX + RF nos resíduos),
                         com tuning via TimeSeriesSplit.
  4. Benchmark      -> o ganho de acurácia é MEDIDO contra baselines (naive sazonal e SARIMAX).
  5. Heterocedasticidade -> teste ARCH-LM e modelagem com GARCH(1,1)-t (biblioteca `arch`).
  6. Caudas pesadas -> VaR/ES (Filtered Historical Simulation) + EVT (GPD) + backtest de Kupiec.
  7. Stress Testing -> cenários macro estruturais + Monte Carlo (GARCH + bootstrap dos resíduos).

LIMITAÇÃO CONHECIDA: o stress usa o modelo estrutural LINEAR (SARIMAX). Efeitos não lineares fora do
intervalo histórico (ex.: interação juros x câmbio) não são capturados, então os resultados devem ser
lidos como um piso de severidade, e não como teto.

Todos os valores monetários estão em R$ mil.

Dependências: pip install numpy pandas scipy scikit-learn statsmodels arch matplotlib seaborn
Execução: python pipeline_risco_liquidez.py   (~1 min; gera relatorio_risco_liquidez.png)
"""

import sqlite3
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_percentage_error, mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox, het_arch
from statsmodels.tsa.statespace.sarimax import SARIMAX
from arch import arch_model

warnings.filterwarnings("ignore")
sns.set_theme(style="whitegrid")
plt.rcParams.update({"font.size": 10, "figure.titlesize": 12})

# CONFIGURAÇÕES

SEED = 42
DATA_INICIO, DATA_FIM = "2021-01-01", "2026-12-01"
TEST_SIZE = 0.20                    # fração final da série reservada para teste (sem embaralhar)
HORIZONTE = 30                      # horizonte do stress test (dias)
N_SIM = 10_000                      # caminhos de Monte Carlo por cenário
NIVEIS = (0.95, 0.99)               # níveis de confiança para VaR / ES
LIMITE_ALERTA_PCT = 0.80            # limite = % do fluxo médio dos últimos 90 dias observados
MACROS = ["Juros", "IPCA", "Cambio"]

CENARIOS = {
    "Base":                    dict(juros=1.00, cambio=1.00, ipca_pp=0.0, vol=1.0),
    "Choque Macro":            dict(juros=1.40, cambio=1.30, ipca_pp=0.0, vol=1.0),
    "Crise Severa":            dict(juros=1.40, cambio=1.30, ipca_pp=2.0, vol=2.0),
}
RAMPA_DIAS = 10                     # o choque macro se instala gradualmente ao longo de N dias


def titulo(txt):
    print(f"\n{'=' * 90}\n{txt}\n{'=' * 90}")

# 1. SIMULAÇÃO DOS DADOS (processo gerador conhecido -> permite validar os modelos)

def simular_dados(seed=SEED):
    """Fluxo de caixa diário (R$ mil) com: tendência, sazonalidade anual e semanal, efeito
    macro (linear + interação não linear juros x câmbio), erros AR(1) com volatilidade GARCH(1,1) e
    inovações t-Student (caudas pesadas) + 3 episódios de crise (um deles dentro do período de teste)."""
    rng = np.random.default_rng(seed)
    datas = pd.date_range(DATA_INICIO, DATA_FIM, freq="D")
    n = len(datas)

    # Episódios de crise: choque em juros/câmbio e amplificação da volatilidade
    crise = np.zeros(n)
    dia_crash = np.zeros(n, dtype=bool)
    for inicio, duracao in [("2023-03-01", 25), ("2025-04-01", 30), ("2026-03-02", 25)]:
        i = datas.get_loc(pd.Timestamp(inicio))
        crise[i:i + duracao] = 1.0
        dia_crash[i] = True
    crise_suave = pd.Series(crise).rolling(5, min_periods=1).mean().values

    # Variáveis macro
    juros, ipca = np.empty(n), np.empty(n)
    juros[0], ipca[0] = 12.25, 4.5
    for t in range(1, n):
        juros[t] = 12.25 + 0.995 * (juros[t - 1] - 12.25) + rng.normal(0, 0.05)
        ipca[t] = 4.50 + 0.990 * (ipca[t - 1] - 4.50) + rng.normal(0, 0.03)
    cambio = 5.0 * np.exp(np.cumsum(rng.normal(0.00005, 0.006, n)))
    juros = juros + 1.5 * crise_suave
    cambio = cambio * (1 + 0.10 * crise_suave)

    # Erro com heterocedasticidade GARCH(1,1) real + t-Student padronizada (choques de crise entram
    # pela própria dinâmica do GARCH, sem amplificação exógena)
    omega, alpha, beta, nu = 6.0, 0.10, 0.86, 5
    z = rng.standard_t(nu, n) / np.sqrt(nu / (nu - 2))
    sigma2, eps = np.empty(n), np.empty(n)
    for t in range(n):
        sigma2[t] = omega / (1 - alpha - beta) if t == 0 else omega + alpha * eps[t - 1] ** 2 + beta * sigma2[t - 1]
        eps[t] = np.sqrt(sigma2[t]) * z[t]
        if dia_crash[t]:                                   # choque negativo extremo no início da crise;
            eps[t] = -3.0 * abs(eps[t])                    # o GARCH propaga o cluster de volatilidade
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = 0.5 * u[t - 1] + eps[t]

    # Componente determinística
    dias = np.arange(n)
    doy = datas.dayofyear.values
    tendencia = 500 + 300 * dias / (n - 1)
    saz_anual = 80 * np.sin(2 * np.pi * doy / 365.25) + 25 * np.cos(4 * np.pi * doy / 365.25)
    saz_semana = np.array([5, 8, 6, 4, 2, -12, -13])[datas.dayofweek]
    macro_linear = -10 * (juros - 12.25) - 35 * (ipca - 4.5) - 40 * (cambio - 5.0)
    # Efeito de "contágio": penalidade extra quando juros e câmbio sobem JUNTOS (não linear)
    macro_convexo = -40 * np.clip(juros - 12.25, 0, None) * np.clip(cambio - 5.0, 0, None)

    fluxo = tendencia + saz_anual + saz_semana + macro_linear + macro_convexo + u
    return pd.DataFrame({"Data": datas, "Fluxo": fluxo, "Juros": juros, "IPCA": ipca, "Cambio": cambio})

# 2. INGESTÃO E ENGENHARIA DE FEATURES VIA SQL

def ingerir_via_sql(df_raw):
    """Grava a base bruta num banco (SQLite em memória, no lugar do DW corporativo) e extrai
    lags e médias móveis com funções de janela. Todas as janelas usam apenas o passado."""
    con = sqlite3.connect(":memory:")
    df_raw.to_sql("fluxo_caixa_diario", con, index=False, if_exists="replace")
    query = """
        SELECT
            Data, Fluxo, Juros, IPCA, Cambio,
            LAG(Fluxo,  1) OVER w AS Lag_1,
            LAG(Fluxo,  7) OVER w AS Lag_7,
            LAG(Fluxo, 14) OVER w AS Lag_14,
            LAG(Fluxo, 30) OVER w AS Lag_30,
            AVG(Fluxo) OVER (ORDER BY Data ROWS BETWEEN  7 PRECEDING AND 1 PRECEDING) AS MM_7D,
            AVG(Fluxo) OVER (ORDER BY Data ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING) AS MM_30D
        FROM fluxo_caixa_diario
        WINDOW w AS (ORDER BY Data)
        ORDER BY Data
    """
    df = pd.read_sql_query(query, con, parse_dates=["Data"]).set_index("Data")
    con.close()
    return df


def engenharia_features(df):
    """Features estacionárias (desvios em relação à média móvel) para que os modelos baseados
    em árvore não precisem extrapolar a tendência."""
    df = df.copy()
    df["Vol_30D"] = df["Fluxo"].shift(1).rolling(30).std()
    df["DiaSemana"] = df.index.dayofweek
    df["Sen_Ano"] = np.sin(2 * np.pi * df.index.dayofyear / 365.25)
    df["Cos_Ano"] = np.cos(2 * np.pi * df.index.dayofyear / 365.25)
    for k in (1, 7, 14, 30):
        df[f"Dev_Lag_{k}"] = df[f"Lag_{k}"] - df["MM_30D"]
    df["Dev_MM7"] = df["MM_7D"] - df["MM_30D"]
    for m in MACROS:
        df[f"{m}_Dev30"] = df[m] - df[m].shift(1).rolling(30).mean()
    return df.dropna()


# 3. MODELOS: BASELINES, ECONOMETRIA (SARIMAX) E MACHINE LEARNING

def construir_exog(index, centros, origem):
    """Regressores do modelo estrutural: tendência, sazonalidade anual (2 harmônicos),
    dummies de dia da semana e macro centrada. Reutilizado para o futuro (stress test)."""
    X = pd.DataFrame(index=index)
    X["Tendencia"] = (index - origem).days / 365.25
    doy = index.dayofyear.values
    for k in (1, 2):
        X[f"Sen{k}"] = np.sin(2 * np.pi * k * doy / 365.25)
        X[f"Cos{k}"] = np.cos(2 * np.pi * k * doy / 365.25)
    for d in range(6):                                  # domingo = categoria de referência
        X[f"Dow{d}"] = (index.dayofweek == d).astype(float)
    return X


def macro_centrada(df_macro, centros):
    return (df_macro[MACROS] - centros).copy()


def metricas(nome, y_true, y_pred):
    mape = mean_absolute_percentage_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return {"Modelo": nome, "MAPE": mape, "RMSE": rmse}


def ajustar_rf(X, y, seed=SEED):
    """Random Forest com tuning de hiperparâmetros respeitando a ordem temporal."""
    espaco = {
        "n_estimators": [150, 250],
        "max_depth": [4, 6, 8, 12],
        "min_samples_leaf": [5, 10, 20],
        "max_features": [0.5, 0.8, 1.0],
    }
    busca = RandomizedSearchCV(
        RandomForestRegressor(random_state=seed, n_jobs=-1),
        espaco, n_iter=8, cv=TimeSeriesSplit(n_splits=4),
        scoring="neg_root_mean_squared_error", random_state=seed, n_jobs=1,
    )
    busca.fit(X, y)
    return busca.best_estimator_, busca.best_params_


# 4. RISCO: GARCH, CAUDAS (VaR / ES / EVT) E BACKTEST

def filtrar_vol(eps, omega, alpha, beta, sigma2_ini, eps_ini):
    """Volatilidade condicional 1 passo à frente (usa só informação até t-1)."""
    s2, prev_s2, prev_e = np.empty(len(eps)), sigma2_ini, eps_ini
    for i, e in enumerate(eps):
        s2[i] = omega + alpha * prev_e ** 2 + beta * prev_s2
        prev_s2, prev_e = s2[i], e
    return np.sqrt(s2)


def kupiec_pof(n_exc, n, p):
    """Teste de cobertura incondicional de Kupiec (H0: taxa de violações = p)."""
    x = n_exc
    ll0 = (n - x) * np.log(1 - p) + x * np.log(p)
    ll1 = 0.0 if x in (0, n) else (n - x) * np.log(1 - x / n) + x * np.log(x / n)
    lr = -2 * (ll0 - ll1)
    return lr, 1 - stats.chi2.cdf(lr, 1)


def evt_gpd(std_resid, p=0.99, q_limiar=0.90):
    """Peaks-over-threshold: ajusta uma GPD à cauda de perdas dos resíduos padronizados."""
    perdas = -np.asarray(std_resid)
    u = np.quantile(perdas, q_limiar)
    exc = perdas[perdas > u] - u
    xi, _, beta = stats.genpareto.fit(exc, floc=0)
    n, n_u = len(perdas), len(exc)
    if abs(xi) < 1e-6:
        var = u - beta * np.log((n / n_u) * (1 - p))
    else:
        var = u + beta / xi * (((n / n_u) * (1 - p)) ** (-xi) - 1)
    es = var / (1 - xi) + (beta - xi * u) / (1 - xi) if xi < 1 else np.nan
    return xi, var, es


# -----------------
# 5. STRESS TESTING

def exog_cenario(indice_fut, ultimo_macro, centros, origem, cfg):
    """Constrói os regressores futuros: macro estressada com rampa + calendário."""
    h = np.arange(1, len(indice_fut) + 1)
    rampa = np.minimum(1.0, h / RAMPA_DIAS)
    macro = pd.DataFrame(index=indice_fut)
    macro["Juros"] = ultimo_macro["Juros"] * (1 + (cfg["juros"] - 1) * rampa)
    macro["Cambio"] = ultimo_macro["Cambio"] * (1 + (cfg["cambio"] - 1) * rampa)
    macro["IPCA"] = ultimo_macro["IPCA"] + cfg["ipca_pp"] * rampa
    X = construir_exog(indice_fut, centros, origem)
    return pd.concat([X, macro_centrada(macro, centros)], axis=1)


def simular_monte_carlo(media, phi, g, sigma2_ini, eps_ini, std_resid, vol_mult, rng):
    """Caminhos = média estrutural + erro AR(1) cujas inovações seguem GARCH(1,1) com
    choques reamostrados dos resíduos padronizados (bootstrap -> preserva as caudas)."""
    H = len(media)
    eps_prev = np.full(N_SIM, eps_ini)
    s2_prev = np.full(N_SIM, sigma2_ini)
    d = np.zeros(N_SIM)
    caminhos = np.empty((N_SIM, H))
    for h in range(H):
        s2 = g["omega"] + g["alpha"] * eps_prev ** 2 + g["beta"] * s2_prev
        eps = np.sqrt(s2) * rng.choice(std_resid, size=N_SIM, replace=True)
        d = phi * d + vol_mult * eps
        caminhos[:, h] = media[h] + d
        eps_prev, s2_prev = eps, s2
    return caminhos


#------------------
# PIPELINE PRINCIPAL

def main():
    rng = np.random.default_rng(SEED)

    # ---------------------------------------------------------------- 1. Dados + SQL
    titulo("1. INGESTÃO (SQL) E ENGENHARIA DE FEATURES")
    df_raw = simular_dados()
    df = engenharia_features(ingerir_via_sql(df_raw))
    n_test = int(len(df) * TEST_SIZE)
    n_train = len(df) - n_test
    idx_train, idx_test = df.index[:n_train], df.index[n_train:]
    print(f"Base: {len(df)} dias úteis de modelagem | treino: {n_train} "
          f"({idx_train[0]:%d/%m/%Y} a {idx_train[-1]:%d/%m/%Y}) | teste: {n_test} "
          f"({idx_test[0]:%d/%m/%Y} a {idx_test[-1]:%d/%m/%Y})")

    y = df["Fluxo"]
    y_train, y_test = y.loc[idx_train], y.loc[idx_test]

    # ---------------------------------------------------------------- 2. Modelos
    titulo("2. MODELAGEM E BENCHMARK (teste fora da amostra, previsão 1 dia à frente)")
    origem = df.index[0]
    centros = df.loc[idx_train, MACROS].mean()
    X_all = pd.concat([construir_exog(df.index, centros, origem), macro_centrada(df, centros)], axis=1)

    # 2a. Baselines
    prev_naive7 = df["Lag_7"].loc[idx_test]
    prev_naive1 = df["Lag_1"].loc[idx_test]

    # 2b. Econométrico: regressão com erros AR(1) (SARIMAX com exógenas)
    # Valores iniciais via OLS: evita que o otimizador pare em um ótimo ruim (macro é muito persistente)
    ols = sm.OLS(y_train, sm.add_constant(X_all.loc[idx_train])).fit()
    phi0 = float(pd.Series(ols.resid).autocorr())
    start = np.r_[ols.params.values, phi0, ols.resid.var() * (1 - phi0 ** 2)]
    sarimax = SARIMAX(y_train, exog=X_all.loc[idx_train], order=(1, 0, 0), trend="c")
    res_tr = sarimax.fit(start_params=start, disp=False, maxiter=2000, method="bfgs")
    assert res_tr.mle_retvals.get("converged", False), "SARIMAX não convergiu"
    res_all = res_tr.apply(endog=y, exog=X_all, refit=False)     # parâmetros fixos, filtra o teste
    prev_sarimax = res_all.fittedvalues.loc[idx_test]
    resid_all = (y - res_all.fittedvalues)
    phi = float(res_tr.params["ar.L1"])
    print(f"SARIMAX: phi(AR1) = {phi:.3f} | coef. Juros = {res_tr.params['Juros']:.2f} | "
          f"IPCA = {res_tr.params['IPCA']:.2f} | Câmbio = {res_tr.params['Cambio']:.2f} (R$ mil por unidade)")

    # 2c. Random Forest "puro" (alvo = desvio do fluxo em relação à média móvel de 30D)
    feat_rf = ([f"Dev_Lag_{k}" for k in (1, 7, 14, 30)] + ["Dev_MM7", "Vol_30D", "DiaSemana", "Sen_Ano", "Cos_Ano"]
               + [f"{m}_Dev30" for m in MACROS])
    rf_puro, p_puro = ajustar_rf(df.loc[idx_train, feat_rf], (y_train - df.loc[idx_train, "MM_30D"]))
    prev_rf = pd.Series(rf_puro.predict(df.loc[idx_test, feat_rf]), index=idx_test) + df.loc[idx_test, "MM_30D"]

    # 2d. Híbrido: SARIMAX + RF modelando o resíduo (captura o que o modelo linear não vê)
    H = df[feat_rf].copy()
    H["Res_Lag_1"] = resid_all.shift(1)
    H["Res_Lag_2"] = resid_all.shift(2)
    H["Res_Lag_7"] = resid_all.shift(7)
    H["Juros_Nivel"] = df["Juros"]
    H["Cambio_Nivel"] = df["Cambio"]
    feat_h = feat_rf + ["Res_Lag_1", "Res_Lag_2", "Res_Lag_7", "Juros_Nivel", "Cambio_Nivel"]
    ok = H.dropna().index
    tr_h, te_h = ok.intersection(idx_train), idx_test
    rf_h, p_h = ajustar_rf(H.loc[tr_h, feat_h], resid_all.loc[tr_h])
    prev_hibrido = prev_sarimax + pd.Series(rf_h.predict(H.loc[te_h, feat_h]), index=te_h)

    preds = {"Econométrico: SARIMAX (macro)": prev_sarimax, "ML puro: Random Forest": prev_rf,
             "Híbrido: SARIMAX + RF(resíduo)": prev_hibrido}
    tab = pd.DataFrame([
        metricas("Baseline: Naive (lag 1)", y_test, prev_naive1),
        metricas("Baseline: Naive sazonal (lag 7)", y_test, prev_naive7),
        metricas("Econométrico: SARIMAX (macro)", y_test, prev_sarimax),
        metricas("ML puro: Random Forest", y_test, prev_rf),
        metricas("Híbrido: SARIMAX + RF(resíduo)", y_test, prev_hibrido),
    ]).set_index("Modelo")
    base_rmse = tab.loc["Baseline: Naive sazonal (lag 7)", "RMSE"]
    sarimax_rmse = tab.loc["Econométrico: SARIMAX (macro)", "RMSE"]
    tab["Ganho RMSE vs Naive-7"] = 1 - tab["RMSE"] / base_rmse
    tab["Ganho RMSE vs SARIMAX"] = 1 - tab["RMSE"] / sarimax_rmse
    fmt = tab.copy()
    fmt["MAPE"] = fmt["MAPE"].map("{:.2%}".format)
    fmt["RMSE"] = fmt["RMSE"].map("{:,.2f}".format)
    for c in ["Ganho RMSE vs Naive-7", "Ganho RMSE vs SARIMAX"]:
        fmt[c] = fmt[c].map("{:+.1%}".format)
    print(fmt.to_string())
    print("(RMSE em R$ mil. Ganho positivo = erro menor. O ganho é um RESULTADO medido, não uma premissa.)")
    melhor = tab.loc[list(preds)].RMSE.idxmin()
    prev_melhor = preds[melhor]
    print(f"Melhor modelo por RMSE no teste: {melhor}")
    print(f"Melhores hiperparâmetros RF puro: {p_puro}")
    print(f"Melhores hiperparâmetros RF híbrido: {p_h}")

    # ---------------------------------------------------------------- 3. Heterocedasticidade
    titulo("3. HETEROCEDASTICIDADE E CAUDAS PESADAS (diagnóstico + GARCH-t)")
    e_train = resid_all.loc[idx_train].iloc[1:]
    lm_stat, lm_p, _, _ = het_arch(e_train, nlags=10)
    lb_pre = acorr_ljungbox(e_train.abs(), lags=[10], return_df=True)["lb_pvalue"].iloc[0]
    jb = stats.jarque_bera(e_train)
    print(f"Resíduos do SARIMAX -> ARCH-LM (10 lags) p={lm_p:.4f} | Ljung-Box em |e| p={lb_pre:.4f} "
          f"-> {'HÁ' if min(lm_p, lb_pre) < 0.05 else 'não há'} heterocedasticidade condicional (clusters de volatilidade)")
    print(f"                       Curtose em excesso = {stats.kurtosis(e_train):.2f} | "
          f"Jarque-Bera p={jb.pvalue:.2g} (normalidade rejeitada => caudas pesadas)")

    garch = arch_model(e_train, mean="Zero", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
    g = {"omega": garch.params["omega"], "alpha": garch.params["alpha[1]"],
         "beta": garch.params["beta[1]"], "nu": garch.params["nu"]}
    std_resid = garch.std_resid.dropna().values
    lb_pos = acorr_ljungbox(np.abs(std_resid), lags=[10], return_df=True)["lb_pvalue"].iloc[0]
    lm_pos = het_arch(std_resid, nlags=10)[1]
    print(f"GARCH(1,1)-t: omega={g['omega']:.3f}, alpha={g['alpha']:.3f}, beta={g['beta']:.3f}, "
          f"nu={g['nu']:.2f} (graus de liberdade -> cauda) | persistência={g['alpha'] + g['beta']:.3f}")
    print(f"Pós-GARCH -> Ljung-Box em |z| p={lb_pos:.3f} (p>0,05 = clusters absorvidos) | ARCH-LM p={lm_pos:.3f}")
    print("Obs.: com t-Student de poucos graus de liberdade o ARCH-LM (baseado em resíduos²) tende a rejeitar "
          "por causa de poucos outliers; por isso o Ljung-Box em |z| é o critério principal.")

    # Volatilidade condicional: treino (ajustada) + teste (filtrada com parâmetros fixos)
    sigma2_ini = float(garch.conditional_volatility.iloc[-1] ** 2)
    eps_ini = float(e_train.iloc[-1])
    sig_test = filtrar_vol(resid_all.loc[idx_test].values, g["omega"], g["alpha"], g["beta"], sigma2_ini, eps_ini)
    sig_test = pd.Series(sig_test, index=idx_test)

    # ---------------------------------------------------------------- 4. VaR / ES / Backtest
    titulo("4. VaR / ES DE FLUXO DE CAIXA 1 DIA À FRENTE E BACKTEST (Kupiec)")
    sd_const = float(e_train.std())
    linhas, var_band = [], {}
    for nivel in NIVEIS:
        a = 1 - nivel
        q_fhs = np.quantile(std_resid, a)
        var_garch = prev_sarimax + sig_test * q_fhs
        var_const = prev_sarimax + sd_const * stats.norm.ppf(a)
        var_band[nivel] = var_garch
        for nome, serie in [("GARCH + FHS (caudas empíricas)", var_garch), ("Normal, vol. constante", var_const)]:
            exc = int((y_test < serie).sum())
            lr, pv = kupiec_pof(exc, len(y_test), a)
            linhas.append({"Nível": f"{nivel:.0%}", "Método": nome, "Violações": exc,
                           "Esperado": round(a * len(y_test), 1), "Taxa obs.": f"{exc / len(y_test):.2%}",
                           "Kupiec p-valor": round(pv, 3), "Aprovado (p>0,05)": "sim" if pv > 0.05 else "NÃO"})
    print(pd.DataFrame(linhas).to_string(index=False))

    xi, var_z, es_z = evt_gpd(std_resid, p=0.99)
    q_fhs99 = np.quantile(std_resid, 0.01)
    es_fhs99 = std_resid[std_resid <= q_fhs99].mean()
    print(f"\nEVT (GPD, limiar = quantil 90% das perdas): xi={xi:.3f} (xi>0 => cauda pesada) | "
          f"VaR99 padronizado: EVT={-var_z:.2f} vs FHS={q_fhs99:.2f} | "
          f"ES99 padronizado: EVT={-es_z:.2f} vs FHS={es_fhs99:.2f}")

    # ---------------------------------------------------------------- 5. Stress testing
    titulo(f"5. STRESS TESTING — horizonte de {HORIZONTE} dias a partir de {df.index[-1]:%d/%m/%Y}")
    ultimo_macro = df[MACROS].iloc[-1]
    limite = LIMITE_ALERTA_PCT * float(y.iloc[-90:].mean())
    indice_fut = pd.date_range(df.index[-1] + pd.Timedelta(days=1), periods=HORIZONTE, freq="D")
    eps_origem = float(resid_all.iloc[-1])
    sigma2_origem = float(g["omega"] + g["alpha"] * eps_origem ** 2 + g["beta"] * sig_test.iloc[-1] ** 2)
    print(f"Limite de alerta de liquidez = {LIMITE_ALERTA_PCT:.0%} do fluxo médio dos últimos 90 dias "
          f"= R$ {limite:,.1f} mil")

    caminhos, linhas = {}, []
    for nome, cfg in CENARIOS.items():
        Xf = exog_cenario(indice_fut, ultimo_macro, centros, origem, cfg)[X_all.columns]
        media = res_all.get_forecast(steps=HORIZONTE, exog=Xf).predicted_mean.values
        c = simular_monte_carlo(media, phi, g, sigma2_origem, eps_origem, std_resid, cfg["vol"], rng)
        caminhos[nome] = (media, c)
        minimo = c.min(axis=1)
        var99 = np.percentile(minimo, 1)
        es99 = minimo[minimo <= var99].mean()
        linhas.append({
            "Cenário": nome,
            "Fluxo médio": c.mean(),
            "Pior dia P1%": var99,
            "ES 99% (mínimo)": es99,
            "P(violar limite)": (minimo < limite).mean(),
            "Dias médios < limite": (c < limite).sum(axis=1).mean(),
            "Buffer adicional (ES99)": max(0.0, limite - es99),
        })
    kpi = pd.DataFrame(linhas).set_index("Cenário")
    fmt = kpi.copy()
    for col in ["Fluxo médio", "Pior dia P1%", "ES 99% (mínimo)", "Buffer adicional (ES99)"]:
        fmt[col] = fmt[col].map("{:,.1f}".format)
    fmt["P(violar limite)"] = fmt["P(violar limite)"].map("{:.1%}".format)
    fmt["Dias médios < limite"] = fmt["Dias médios < limite"].map("{:.1f}".format)
    print(fmt.to_string())
    print("(valores em R$ mil; 'Pior dia P1%' = 1º percentil do MENOR fluxo diário dentro do horizonte; "
          "'Buffer adicional' = quanto falta para o ES99 atingir o limite.)")

    # Por que o stress é feito no modelo estrutural: árvores não extrapolam
    choque_rf = df.loc[idx_test, feat_rf].copy()
    for m, mult in [("Juros", 1.40), ("Cambio", 1.30)]:
        choque_rf[f"{m}_Dev30"] = choque_rf[f"{m}_Dev30"] + (mult - 1) * df.loc[idx_test, m]
    delta_rf = (rf_puro.predict(choque_rf) - rf_puro.predict(df.loc[idx_test, feat_rf])).mean()
    delta_est = (res_tr.params["Juros"] * 0.40 * df.loc[idx_test, "Juros"].mean()
                 + res_tr.params["Cambio"] * 0.30 * df.loc[idx_test, "Cambio"].mean())
    print(f"\nSensibilidade ao choque (juros +40%, câmbio +30%): modelo estrutural = {delta_est:,.1f} | "
          f"RF puro = {delta_rf:,.1f} (R$ mil/dia). Árvores subestimam choques fora do suporte "
          f"observado, por isso o stress usa o modelo estrutural + Monte Carlo.")

    # ---------------------------------------------------------------- 6. Visualização
    titulo("6. VISUALIZAÇÃO EXECUTIVA")
    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 2, hspace=0.32, wspace=0.18)

    ax1 = fig.add_subplot(gs[0, :])
    j = slice(-90, None)
    ax1.plot(y_test.index[j], y_test.values[j], color="#1f77b4", lw=1.4, label="Fluxo real")
    ax1.plot(y_test.index[j], prev_melhor.values[j], color="#2ca02c", ls="--", lw=1.4, label=f"Previsão ({melhor.split(':')[0].lower()})")
    ax1.fill_between(y_test.index[j], var_band[0.99].values[j], prev_sarimax.values[j],
                     color="#ff7f0e", alpha=0.18, label="Faixa até VaR 99% (GARCH + FHS)")
    ax1.axhline(limite, color="black", ls="-.", alpha=0.7, label="Limite de alerta de liquidez")
    ax1.set_title("Backtest fora da amostra: últimos 90 dias")
    ax1.set_ylabel("R$ mil")
    ax1.set_ylim(top=ax1.get_ylim()[1] + 25)
    ax1.legend(loc="upper left", frameon=True, ncol=2)

    ax2 = fig.add_subplot(gs[1, 0])
    vol_total = pd.concat([garch.conditional_volatility, sig_test])
    ax2.plot(vol_total.index, vol_total.values, color="#d62728", lw=1)
    ax2.axvline(idx_test[0], color="gray", ls=":", label="Início do teste")
    ax2.set_title("Volatilidade condicional (GARCH-t): clusters de crise")
    ax2.set_ylabel("Desvio-padrão condicional (R$ mil)")
    ax2.legend()

    ax3 = fig.add_subplot(gs[1, 1])
    cores = {"Base": "#2ca02c", "Choque Macro": "#ff7f0e", "Crise Severa": "#d62728"}
    for nome, (media, c) in caminhos.items():
        p5, p50, p95 = np.percentile(c, [5, 50, 95], axis=0)
        ax3.plot(indice_fut, p50, color=cores[nome], lw=1.8, label=f"{nome} (mediana)")
        ax3.fill_between(indice_fut, p5, p95, color=cores[nome], alpha=0.12)
    ax3.axhline(limite, color="black", ls="-.", alpha=0.7, label="Limite de alerta")
    ax3.set_title(f"Stress test Monte Carlo ({HORIZONTE} dias): mediana e banda P5–P95")
    ax3.tick_params(axis="x", rotation=30)
    ax3.legend(loc="lower left", fontsize=8)

    fig.suptitle("Risco de Liquidez — Previsão, Volatilidade e Stress Testing (dados sintéticos)", y=0.96)
    fig.savefig("relatorio_risco_liquidez.png", dpi=150, bbox_inches="tight")
    print("Figura salva em 'relatorio_risco_liquidez.png'.")
    plt.show()
    print("\nPipeline executado com sucesso.")


if __name__ == "__main__":
    main()
