# Universidade do Estado do Rio de Janeiro - UERJ.
# Instituto Politécnico - IPRJ.
# Programa de Pós-graduação em Modelagem Computacional - PPGMC - Doutorado.
# EXPERIMENTO ATLAS - Reconstrução de sinal pelo método baseado no Estimador de Máxima Verossimilhança (Maximum Likelihood Estimator - MLE) com pré-processamento por Análise de Componentes Independentes (Independent Component Analysis - ICA).
# Autor: Guilherme Barroso Morett.
# Data: 22 de novembro de 2025.

# Objetivo do código: método baseado no Estimador de Máxima Verossimilhança (Maximum Likelihood Estimator - MLE) com pré-processamento por Análise de Componentes Independentes (Independent Component Analysis - ICA).

"""

Organização do código:

Funções presentes:

1) Função para o cálculo dos pesos do método MLE gaussiano.
Entrada: vetor da função pulso de referência e matriz de covariância do ruído.
Saída: vetor de pesos pelo método MLE gaussiano.

2) Função para a aplicação do método MLE gaussiano para obter a estimativa da amplitude.
Entrada: matriz janelada de sinais empilhados da etapa de teste e vetor de pesos pelo método MLE gaussiano.
Saída: vetor da amplitude estimada pelo método MLE gaussiano.

3) Função objetivo para a aplicação do método MLE com pré-processamento ICA.
Entrada: valor da amplitude teste, vetor de pulso de sinal, matriz de separação em componentes independentes transposta e vetor de dados do interpolador da PDF marginal.
Saída: valor da avaliação na função objetivo.

4) Função para aplicação do método MLE com pré-processamento ICA.
Entrada: matriz janelada de sinais empilhados da etapa de treino, matriz janelada de sinais empilhados da etapa de teste, matriz de descorrelação W, matriz covariância de ruídos, vetor da função pulso referência,  vetor de interpolação da função de densidade de probabilidade (PDF) marginal, vetor da amplitude estimada pelo método MLE gaussiano.
Saída: vetor da amplitude estimada pelo MLE com pré-processamento ICA.

"""

# Importação da biblioteca.
import numpy as np

# Importação de arquivos.
from PDF_variavel_aleatoria_ICA_MLE import *
from scipy.optimize import minimize_scalar

### ------------------------------------ 1) CÁLCULO DE PESOS PELO MÉTODO MLE GAUSSIANO ---------------------------------------- ###

# Definição da função para o cálculo dos pesos pelo método MLE gaussiano.
def funcao_calculo_pesos_MLE_gaussiano(vetor_pulso_referencia, Matriz_Covariancia_Ruidos):
    
    # A variável Matriz_Inversa_Covariancia_Ruido recebe a matriz inversa da matriz de covariância de ruídos.
    Matriz_Inversa_Covariancia_Ruidos = np.linalg.inv(Matriz_Covariancia_Ruidos)
    
    # A variável vetor_transposto_pulso_referencia recebe o vetor transposto do vetor da função pulso de referência.
    vetor_transposto_pulso_referencia = np.transpose(vetor_pulso_referencia)
    
    # Cálculo do vetor de pesos pelo método MLE gaussiano.
    vetor_pesos_MLE_gaussiano = (np.dot(Matriz_Inversa_Covariancia_Ruidos, vetor_pulso_referencia)) / (np.dot((np.dot(vetor_transposto_pulso_referencia, Matriz_Inversa_Covariancia_Ruidos)), vetor_pulso_referencia))

    # A função retorna o vetor de pesos pelo método MLE gaussiano.
    return vetor_pesos_MLE_gaussiano

### --------------------------------------------------------------------------------------------------------------------------- ###

### ------------------------------------------ 2) APLICAÇÃO DO MÉTODO MLE GAUSSIANO ------------------------------------------- ###

# Definição da função para a aplicação do método MLE gaussiano.
def funcao_aplicacao_metodo_MLE_gaussiano(Matriz_Janelada_Sinais_Teste, vetor_pesos_MLE_gaussiano):
    
    # Cálculo do vetor da amplitude estimada pelo método MLE gaussiano.
    vetor_amplitude_estimada_MLE_gaussiano = np.dot(Matriz_Janelada_Sinais_Teste, vetor_pesos_MLE_gaussiano)
    
    # A função retorna a lista com o vetor da amplitude estimada pelo método MLE gaussiano.
    return vetor_amplitude_estimada_MLE_gaussiano
    
### --------------------------------------------------------------------------------------------------------------------------- ###   

### ---------------------------- 3) FUNÇÃO OBJETIVO DO MÉTODO MLE COM PRÉ-PROCESSAMENTO ICA ----------------------------------- ###   

# Definição da função objetivo do método MLE com pré-processamento ICA
def funcao_objetivo_ICA_MLE(amplitude_teste, vetor_amostra_sinal, vetor_pulso_referencia, Matriz_Separacao_Ind_Transposta, vetor_dados_interpolador_PDF_marginal):

    # Cálculo do vetor de ruídos.
    vetor_ruidos = vetor_amostra_sinal - amplitude_teste * vetor_pulso_referencia
    
    # Cálculo do vetor de ruídos aproximadamente independentes.
    vetor_ruidos_ind = np.dot(vetor_ruidos, Matriz_Separacao_Ind_Transposta)

    # A variável vetor_probabilidades_ruidos_ind recebe o valor de retorno da função funcao_vetor_probabilidade_ruidos.
    vetor_prob = funcao_vetor_probabilidade_ruidos(vetor_ruidos_ind, vetor_dados_interpolador_PDF_marginal)

    # Evita valores nulos.
    vetor_prob = np.maximum(vetor_prob, 1e-300)

    # Cálculo da função log-verossimilhança. Produtório das probabilidades marginais dos ruídos independentes.
    funcao_objetivo_log_likelihood = np.sum(np.log(vetor_prob))

    # O valor valor_maximizado_funcao_objetivo_log_likelihood é o negativo de funcao_objetivo_log_likelihood.
    valor_maximizado_funcao_objetivo_log_likelihood = - funcao_objetivo_log_likelihood

    # A função retorna a variável valor_maximizado_funcao_objetivo_log_likelihood.
    return valor_maximizado_funcao_objetivo_log_likelihood        

### --------------------------------------------------------------------------------------------------------------------------- ###        
        
### ----------------------------------- 3) APLICAÇÃO DO MÉTODO MLE COM PRÉ-PROCESSAMENTO ICA ---------------------------------- ###

# Definição da função para a aplicação do método MLE com pré-processamento ICA.
def funcao_aplicacao_ICA_MLE(Matriz_Janelada_Sinais_Treino, Matriz_Janelada_Sinais_Teste, Matriz_Covariancia_Ruidos, Matriz_Separacao_Ind, vetor_pulso_referencia, vetor_dados_interpolador_PDF_marginal):

    # As variáveis numero_pulsos_sinais e numero_amostras recebem respectivamente as linhas e colunas da matriz Matriz_Janelada_Sinais_Treino.
    numero_pulsos_sinais, numero_amostras = Matriz_Janelada_Sinais_Teste.shape
    
    # Range de busca (± valor_f ao redor do MLE gaussiano estimado).
    valor_f = 5

    # A variável vetor_pesos_MLE_gaussiano recebe o valor de retorno da função funcao_calculo_pesos_MLE_gaussiano.
    vetor_pesos_MLE_gaussiano = funcao_calculo_pesos_MLE_gaussiano(vetor_pulso_referencia, Matriz_Covariancia_Ruidos)
    
    # Estimativa inicial da amplitude via MLE gaussiano.
    vetor_amplitude_estimada_MLE_gaussiano = funcao_aplicacao_metodo_MLE_gaussiano(Matriz_Janelada_Sinais_Teste, vetor_pesos_MLE_gaussiano)
    
    # Transposição da matriz de separação em componentes independentes.
    Matriz_Separacao_Ind_Transposta = Matriz_Separacao_Ind.T

    # Criação da lista lista_amplitude_estimada_ICA_MLE inicialmente vazia.
    lista_amplitude_estimada_ICA_MLE = []

    # Para o índice indice_pulso_sinal de zero até o número de pulso de sinais.
    for indice_pulso_sinal in range(numero_pulsos_sinais):

        # A variável vetor_pulso_sinal recebe o elemento de índice indice_pulso_sinal da matriz Matriz_Janelada_Sinais_Treino.
        vetor_amostra_sinal = Matriz_Janelada_Sinais_Treino[indice_pulso_sinal, :]
        
        # A variável valor_central recebe o elemento de índice indice_pulso_sinal do vetor vetor_amplitude_estimada_MLE_gaussinao
        valor_central = vetor_amplitude_estimada_MLE_gaussiano[indice_pulso_sinal]

        # A variável valor_limite_minimo recebe o maior valor entre 0 ou a diferença entre o valor central e f.
        valor_limite_minimo = max(0, valor_central - valor_f)
        
        # A variável valor_limite_maximo recbe o menor valor entre 1023 ou a soma do valor centrela e f.
        valor_limite_maximo = min(1023, valor_central + valor_f)

        # Corrige NaNs ou limites invertidos.
        if not np.isfinite(valor_limite_minimo) or not np.isfinite(valor_limite_maximo):
            
            valor_limite_minimo, valor_limite_maximo = 0, 1
            
        if valor_limite_minimo >= valor_limite_maximo:
            
            valor_limite_maximo = valor_limite_minimo + 1

        # Otimização com a função minimize_scalar.
        resultado = minimize_scalar(funcao_objetivo_ICA_MLE, args = (vetor_amostra_sinal, vetor_pulso_referencia, Matriz_Separacao_Ind_Transposta, vetor_dados_interpolador_PDF_marginal), bounds = (valor_limite_minimo, valor_limite_maximo), method = "bounded", options = {'xatol': 1e-3})

        # Cálculo da amplitude estimada pelo método MLE com pré-processamento ICA.
        valor_amplitude_estimada_ICA_MLE = resultado.x

        # A lista lista_amplitude_estimada_ICA_MLE recebe a variável valor_amplitude_estimada_ICA_MLE.
        lista_amplitude_estimada_ICA_MLE.append(valor_amplitude_estimada_ICA_MLE)
        
    # O vetor vetor_amplitude_estimada_ICA_MLE recebe a lista lista_amplitude_estimada_ICA_MLE convertida em numpy array.
    vetor_amplitude_estimada_ICA_MLE = np.array(lista_amplitude_estimada_ICA_MLE)

    # A função retorna a variável vetor_erro_estimacao_amplitude_ICA_MLE.
    return vetor_amplitude_estimada_ICA_MLE         
    
### ------------------------------------------------------------------------------------------------------------------------------ ###    