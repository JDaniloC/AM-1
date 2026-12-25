# SAINT, gradient boosting e AutoML em dados tabulares

> Estudo comparativo de modelos de classificação em 30 conjuntos de dados pequenos do benchmark OpenML-CC18.

<p align="center">
  <img alt="Comparação das métricas médias de cada modelo" src="./metricas.png" width="100%">
</p>

## O que foi comparado

- **Deep learning:** SAINT, uma rede com mecanismos de atenção para dados tabulares.
- **Gradient boosting:** LightGBM, XGBoost e CatBoost.
- **AutoML:** AutoGluon e Auto-Sklearn 2.0.

Os modelos foram medidos por AUC (um contra um), acurácia, G-Mean, entropia cruzada e tempo de execução.

## Resultado

Em AUC, o Auto-Sklearn 2.0 teve a melhor posição média e o SAINT a pior. O teste de Friedman apontou diferença significativa entre os modelos.

<p align="center">
  <img alt="Diagrama de diferença crítica para AUC: quanto menor o número, melhor a posição média" src="./diferenca-critica.png" width="80%">
</p>

## Como foi feito

- Python 3.8 em Jupyter Notebooks, com ambiente em dev container.
- Divisão de 70% para treino e 30% para teste.
- Busca aleatória de hiperparâmetros, com validação cruzada estratificada nos modelos de gradient boosting e um conjunto de validação separado no SAINT.
- Pré-processamento com codificação das categorias, normalização e PCA quando há mais de 100 atributos.
- Teste de Friedman, pós-teste de Nemenyi e diagramas de diferença crítica, seguindo o protocolo de Demšar.
- Relatório técnico em Markdown.

## Contexto

Projeto final de Aprendizagem de Máquina, semestre 2025.2.

[Ver o código no GitHub](https://github.com/JDaniloC/AM-1)
