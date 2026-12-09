# Risco de Liquidez: Previsão de Fluxo de Caixa, Volatilidade e Stress Testing
 
Pipeline em Python que combina **econometria**, **machine learning** e **gestão de risco** para projetar fluxo de caixa diário, medir risco de cauda e simular cenários de estresse macroeconômico.
 
> **Projeto demonstrativo com dados sintéticos.** Todos os dados são gerados por uma simulação com processo gerador conhecido (semente fixa). Nenhum dado real de empresa é usado, e os números abaixo mostram que o método funciona, **não** o desempenho que ele teria em dados reais.
 
![Relatório executivo](notebooks/relatorio_risco_liquidez.png)
 
---
 
## O que o pipeline faz
 
| Etapa | O que é feito | Ferramentas |
|---|---|---|
| 1. Ingestão e features | Os dados são gravados em um banco (SQLite em memória, no lugar de um DW) e os lags e médias móveis saem de uma query com funções de janela, usando só o passado. | SQL, `sqlite3`, Pandas |
| 2. Modelagem e benchmark | Compara baselines (naive lag 1 e lag 7), SARIMAX com variáveis macro, Random Forest puro e um híbrido (SARIMAX + RF nos resíduos). Tuning com `RandomizedSearchCV` e `TimeSeriesSplit`. | Statsmodels, Scikit-Learn |
| 3. Heterocedasticidade e caudas | Testes ARCH-LM, Ljung-Box e Jarque-Bera, depois GARCH(1,1) com t-Student. | `arch`, Statsmodels, SciPy |
| 4. Risco de cauda | VaR e ES de 1 dia por simulação histórica filtrada (GARCH + resíduos empíricos), EVT (GPD) e backtest de Kupiec contra um VaR normal com volatilidade constante. | NumPy, SciPy |
| 5. Stress testing | Três cenários macro (Base, Choque Macro, Crise Severa) com Monte Carlo de 10 mil caminhos em 30 dias. As inovações vêm do GARCH com bootstrap dos resíduos padronizados. | NumPy |
| 6. Visualização | Backtest com faixa de VaR, volatilidade condicional e fan chart dos cenários. | Matplotlib, Seaborn |
 
### Dados simulados
 
O fluxo de caixa diário (em R$ mil) inclui:
 
- tendência e sazonalidade anual e semanal;
- efeito linear de juros, IPCA e câmbio, mais uma interação não linear juros × câmbio;
- erros AR(1) com volatilidade GARCH(1,1) e inovações t-Student (caudas pesadas);
- três episódios de crise, um deles dentro do período de teste.
 
Como o processo gerador é conhecido, é possível checar se os modelos recuperam os parâmetros verdadeiros (por exemplo, φ ≈ 0,5 e câmbio ≈ −40).
 
---
 
## Como executar
 
```bash
pip install numpy pandas scipy scikit-learn statsmodels arch matplotlib seaborn
python pipeline_risco_liquidez.py
```
 
A execução leva cerca de 1 minuto e gera `relatorio_risco_liquidez.png`. Os parâmetros (período, tamanho do teste, horizonte, cenários, limite de liquidez) ficam no bloco `CONFIGURAÇÕES` no topo do script.
 
---
 
## Resultados da execução de referência
 
Valores em R$ mil, previsão 1 dia à frente, teste fora da amostra (426 dias, split temporal sem embaralhar).
 
### Acurácia
 
| Modelo | MAPE | RMSE | Ganho de RMSE vs Naive-7 | Ganho de RMSE vs SARIMAX |
|---|---|---|---|---|
| Baseline: Naive (lag 1) | 1,55% | 13,89 | +40,5% | −40,4% |
| Baseline: Naive sazonal (lag 7) | 2,27% | 23,35 | — | −136,0% |
| Econométrico: SARIMAX (macro) | 1,06% | 9,89 | +57,6% | — |
| ML puro: Random Forest | 1,20% | 11,52 | +50,7% | −16,5% |
| **Híbrido: SARIMAX + RF (resíduo)** | **0,98%** | **9,21** | **+60,5%** | **+6,9%** |
 
O ganho é uma saída medida pelo código, não uma premissa. Neste experimento o ganho incremental do ML sobre o modelo econométrico é modesto (6,9%), e o RF sozinho perde para o SARIMAX.
 
### Heterocedasticidade e caudas
 
- Os resíduos do SARIMAX mostram clusters de volatilidade (ARCH-LM e Ljung-Box com p < 0,001) e caudas pesadas (curtose em excesso ≈ 3,6).
- O GARCH(1,1)-t estimou persistência de 0,97 e ν ≈ 6,3 graus de liberdade. Após o ajuste, o Ljung-Box em |z| dá p = 0,63, ou seja, os clusters foram absorvidos.
- Com t-Student de poucos graus de liberdade, o ARCH-LM baseado em resíduos² continua rejeitando por causa de poucos outliers, por isso o critério principal é o Ljung-Box em |z|.
- A GPD estimou ξ ≈ 0,08 (cauda levemente pesada), e o ES 99% por EVT coincide com o obtido por simulação histórica filtrada.
 
### Backtest de VaR (Kupiec)
 
| Nível | Método | Violações (obs. / esperado) | p-valor | Aprovado |
|---|---|---|---|---|
| 95% | GARCH + FHS | 14 / 21,3 | 0,084 | sim |
| 95% | Normal, vol. constante | 11 / 21,3 | 0,012 | **não** |
| 99% | GARCH + FHS | 3 / 4,3 | 0,517 | sim |
| 99% | Normal, vol. constante | 2 / 4,3 | 0,220 | sim |
 
### Stress test (horizonte de 30 dias, limite de alerta = R$ 517,1 mil)
 
| Cenário | Fluxo médio | ES 99% do mínimo | P(violar limite) | Buffer adicional |
|---|---|---|---|---|
| Base | 717,0 | 574,9 | 0,0% | 0,0 |
| Choque Macro (juros +40%, câmbio +30%) | 566,1 | 391,5 | 75,6% | 125,6 |
| Crise Severa (choque macro + IPCA +2 p.p. + volatilidade ×2) | 522,6 | 208,1 | 100,0% | 309,0 |
 
*Buffer adicional* é quanto falta para o ES 99% do menor fluxo diário atingir o limite. Os choques macro entram em rampa de 10 dias.
 
---
 
## Limitações
 
- **Dados sintéticos.** O desempenho em dados reais pode ser bem diferente. As conclusões dependem da semente e da calibração da simulação, e versões diferentes das bibliotecas podem alterar levemente os números.
- **O stress test usa um modelo linear.** Árvores de decisão não extrapolam fora do intervalo histórico (no experimento, o RF reage ao choque com −6,8 contra −166,5 do modelo estrutural), então o stress usa o SARIMAX. Em contrapartida, efeitos não lineares fora do histórico, como a interação juros × câmbio, não são capturados. Leia os resultados como **piso de severidade**, não como teto.
- **Previsão de 1 dia à frente com macro conhecida.** As variáveis macro do dia são tratadas como observáveis no momento da previsão. Em produção seria preciso prevê-las ou usar defasagens.
- **O backtest é curto para o nível de 99%.** Com 426 observações, o esperado são cerca de 4 violações, então o teste de Kupiec tem pouco poder nesse nível.
- **O VaR do backtest usa a média do SARIMAX**, que é o modelo sobre o qual o GARCH foi estimado, e não a do híbrido.
 
---
 
## Adaptação para dados reais
 
1. Substituir `simular_dados()` por uma leitura da base real, mantendo as colunas `Data`, `Fluxo`, `Juros`, `IPCA` e `Cambio`.
2. Trocar o SQLite pela conexão ao banco corporativo, mantendo a query com funções de janela.
3. Recalibrar `CENARIOS` e `LIMITE_ALERTA_PCT` com a política de liquidez da instituição.
4. Revalidar os diagnósticos (ARCH, Kupiec, estabilidade dos coeficientes) antes de usar os resultados em decisões.
 
---
 
## Stack
 
Python · Pandas · NumPy · SciPy · Scikit-Learn · Statsmodels · Arch (GARCH) · SQL (SQLite) · Matplotlib · Seaborn

## 📄 Licença

Este projeto está licenciado sob a **Apache License 2.0** — veja o arquivo [LICENSE](LICENSE) para mais detalhes.

Copyright © 2026 [Clemerson O. S. Menezes.]

 
