# Universidade do Estado do Rio de Janeiro - UERJ.
# Instituto Politécnico - IPRJ.
# Programa de Pós-graduação em Modelagem Computacional - PPGMC - Doutorado.
# EXPERIMENTO ATLAS - Reconstrução de sinal pelo método baseado no Estimador de Máxima Verossimilhança (Maximum Likelihood Estimator - MLE) com pré-processamento por Análise de Componentes Independentes (Independent Component Analysis - ICA).
# Autor: Guilherme Barroso Morett.
# Data: 22 de novembro de 2025.

# Objetivo do código: cálculo do erro de estimação pelo método baseado no Estimador de Máxima Verossimilhança (Maximum Likelihood Estimator - MLE) com pré-processamento por Análise de Componentes Independentes (Independent Component Analysis - ICA).

"""

Organização do código:

Funções presentes:

1) Função para o cálculo do erro de estimação da amplitude pelo método MLE com pré-processamento ICA.
Entrada: vetor da amplitude de referência e o vetor da amplitude estimada.
Saída: vetor do erro de estimação da amplitude.

2) Função para o cálculo dos dados estatísticos do erro de estimação da amplitude pelo método MLE com pré-processamento ICA.
Entrada: vetor do erro de estimação da amplitude.
Saída: dados estatísticos do vetor do erro de estimação da amplitude.

"""

# Importação da biblioteca.
import numpy as np

### -------------------- 1) ERRO DE ESTIMAÇÃO DA AMPLITUDE PELO MÉTODO MLE COM PRÉ-PROCESSAMENTO ICA -------------------------- ###

# Definição da função para o cálculo do erro de estimação da amplitude.
def funcao_erro_estimacao_amplitude(vetor_amplitude_referencia, vetor_amplitude_estimada):
    
    # Cálculo do erro de estimação da amplitude.
    vetor_erro_estimacao_amplitude = vetor_amplitude_referencia-vetor_amplitude_estimada
    
    # A função retorna o vetor do erro de estimação da amplitude.
    return vetor_erro_estimacao_amplitude

### --------------------------------------------------------------------------------------------------------------------------- ###

### ------------ 2) DADOS ESTATÍSTICOS DO ERRO DE ESTIMAÇÃO DA AMPLITUDE PELO MÉTODO MLE COM PRÉ-PROCESSAMENTO ICA ------------ ###

# Definição da função para o cálculo dos dados estatísticos do erro de estimação da amplitude pelo método MLE com pré-processamento ICA.
def funcao_dados_estatisticos_erro_estimacao_amplitude(vetor_erro_estimacao_amplitude):
    
    # Obs.: a correção de Bessel não é aplicada.
    
    # Cálculo da média do erro de estimação da amplitude.
    valor_media_erro_estimacao_amplitude = np.mean(vetor_erro_estimacao_amplitude)
    
    # Cálculo da variância do erro de estimação da amplitude.
    valor_variancia_erro_estimacao_amplitude = np.var(vetor_erro_estimacao_amplitude, ddof = 0)
    
    # Cálculo do desvio padrão do erro de estimação da amplitude.
    valor_desvio_padrao_erro_estimacao_amplitude = np.std(vetor_erro_estimacao_amplitude, ddof = 0)
    
    # A função retorna os dados estatísticos do erro de estimação da amplitude.
    return valor_media_erro_estimacao_amplitude, valor_variancia_erro_estimacao_amplitude, valor_desvio_padrao_erro_estimacao_amplitude

### --------------------------------------------------------------------------------------------------------------------------- ###