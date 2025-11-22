# Universidade do Estado do Rio de Janeiro - UERJ.
# Instituto Politécnico - IPRJ.
# Programa de Pós-graduação em Modelagem Computacional - PPGMC - Doutorado.
# EXPERIMENTO ATLAS - Reconstrução de sinal pelo método baseado no Estimador de Máxima Verossimilhança (Maximum Likelihood Estimator - MLE) com pré-processamento por Análise de Componentes Independentes (Independent Component Analysis - ICA).
# Autor: Guilherme Barroso Morett.
# Data: 22 de novembro de 2025.

# Objetivo do código: cálculo da informação mútua (Mutual Information - MI) entre variáveis aleatórias e a Análise de Componentes Independentes (Independent Component Analysis - ICA).

""" 

Organização do código:

Funções presentes:

1) Função para calcular a matriz de informação mútua entre as variáveis aleatórias discretas.
Entrada: número de janelamento e matriz janelada de dados.
Saída: matriz da informação mútua das variáveis discretizadas.

2) Função para o cálculo da informação mútua total.
Entrada: matriz de informação mútua.
Saída: valor da informação mútua total.

3) Função para a aplicação da Fast ICA nas amostras de variáveis aleatórias.
Entrada: número de janelamento e matriz janelada de dados.
Saída: matriz de componentes indenpendentes e matriz de descorrelação.

"""

# Importação de bibliotecas.
import numpy as np
from sklearn.decomposition import FastICA

# Importação dos arquivos.
from leitura_dados_ruidos_ICA_MLE import *
from PDF_variavel_aleatoria_ICA_MLE import *


### ------------------- 1) FUNÇÃO PARA CALCULAR A MATRIZ DE INFORMAÇÃO MÚTUA ENTRE AS VARIÁVEIS ALEATÓRIAS ----------------------- ###

# Definição da função para calcular a informação mútua entre as variáveis aleatórias discretas.
def funcao_matriz_informacao_mutua(numero_janelamento, Matriz_Janelada_Dados):
    
    # A variável numero_X recebe o numero de janelamento.
    numero_X = numero_janelamento
    
    # A variável Matriz_MI é definida inicialmente como uma matriz nula.
    Matriz_MI = np.zeros((numero_X, numero_X), dtype = float)

    # Para o índice indice_X1 de zero até o número de variáveis.
    for indice_X1 in range(numero_X):
        
        # Para o índice_X2 de zero até o número de variáveis.
        for indice_X2 in range(numero_X):

            # A variável vetor_X1 recebe a coluna de índice indice_X1 da matriz Matriz_Janelada_Dados.
            vetor_X1 = Matriz_Janelada_Dados[:, indice_X1]
            
            # A variável vetor_X2 recebe a coluna de índice indice_X2 da matriz Matriz_Janelada_Dados.
            vetor_X2 = Matriz_Janelada_Dados[:, indice_X2]

            # PDFs marginais e conjunta.
            _, p_X1 = funcao_valores_discretos_PDF_marginal(vetor_X1)
            _, p_X2 = funcao_valores_discretos_PDF_marginal(vetor_X2)
            _, _, p_X1X2, _, _ = funcao_valores_discretos_PDF_conjunta(vetor_X1, vetor_X2)

            # Normaliza para garantir soma unitária das probabilidades.
            p_X1 /= np.sum(p_X1)
            p_X2 /= np.sum(p_X2)
            p_X1X2 /= np.sum(p_X1X2)

            # A variável valor_MI inialmente é nula.
            valor_MI = 0.0
            
            # A varável número de amostras discretas de X1 recebe o tamalho do vetor de p_X1.
            numero_amostras_discretas_X1 = len(p_X1)
            
            # A varável número de amostras discretas de X2 recebe o tamalho do vetor de p_X2.
            numero_amostras_discretas_X2 = len(p_X2)

            # Para o índice indice_amostra_discreta_X1 de zero até o número de amostras discretas de X1.
            for indice_amostra_discreta_X1 in range(numero_amostras_discretas_X1):
                
                # Para o índice indice_amostra_discreta_X2 de zero até o número de amostras discretas de X2.
                for indice_amostra_discreta_X2 in range(numero_amostras_discretas_X2):
                    
                    # Valores das PDFs marginais e conjunta.
                    pxy = p_X1X2[indice_amostra_discreta_X1, indice_amostra_discreta_X2]
                    px = p_X1[indice_amostra_discreta_X1]
                    py = p_X2[indice_amostra_discreta_X2]
                    
                    # Caso alguma probabilidade seja maior que zero. Evita dar valores negativos e NaN.
                    if pxy > 0 and px > 0 and py > 0:
                        
                        # Cálculo do valor da MI.
                        valor_MI += pxy * np.log2(pxy / (px * py))

            # O elemento de índices indice_X1 e indice_X2 da matriz Matriz_MI recebe o valor_MI.
            Matriz_MI[indice_X1, indice_X2] = valor_MI

    # A função retorna a matriz Matriz_MI.
    return Matriz_MI

### ------------------------------------------------------------------------------------------------------------------------------ ###
 
### --------------------------------- 2) CÁLCULO DA INFORMAÇÃO MÚTUA TOTAL ------------------------------------------------------- ### 

# Definição da função para o cálculo da informação mútua total.
def funcao_informacao_mutua_total(Matriz_MI):
    
    # As variáveis numero_linhas_matriz_MI e numero_colunas_matriz_MI recebem o número de linhas e colunas da matriz de informação mútua, respectivamente.
    numero_linhas_matriz_MI, numero_colunas_matriz_MI = Matriz_MI.shape
    
    # A variável valor_soma_matriz_triangular_superior_sem_diagonal inicialmente é nula.
    valor_soma_matriz_triangular_superior_sem_diagonal = 0
    
    # A variável valor_soma_matriz_triangular_inferior_com_diagonal inicialmente é nula.
    valor_soma_matriz_triangular_inferior_com_diagonal = 0
    
    # Para o índice indice_linha de zero até o número total de linhas.
    for indice_linha in range(numero_linhas_matriz_MI):
        
        # Para o índice indice_coluna de zero até o número total de colunas.
        for indice_coluna in range(numero_colunas_matriz_MI):
            
            # Caso o indice_linha seja menor que indice_coluna.
            if indice_linha < indice_coluna:
                
                # A variável valor_soma_matriz_triangular_superior_sem_diagonal recebe a soma de todos os elementos da matriz superior da informação mútua sem a diagonal principal.
                valor_soma_matriz_triangular_superior_sem_diagonal += Matriz_MI[indice_linha, indice_coluna]
                
            # Caso contrário.
            else:
                
                # A variável valor_soma_matriz_triangular_inferior_com_diagonal recebe a soma de todos os elementos da matriz inferior da informação mútua com a diagonal principal.
                valor_soma_matriz_triangular_inferior_com_diagonal += Matriz_MI[indice_linha, indice_coluna]
     
    # Cálculo do valor da informação mútua total.           
    valor_MI_total = valor_soma_matriz_triangular_superior_sem_diagonal / valor_soma_matriz_triangular_inferior_com_diagonal
    
    # Cálculo percentual do valor da informação mútua total.
    valor_MI_total_percentual = valor_MI_total * 100
    
    # A função retorna a variável valor_MI_total_percentual.
    return valor_MI_total_percentual
            
### ------------------------------------------------------------------------------------------------------------------------------ ###            

### -------------------- 3) FUNÇÃO PARA A APLICAÇÃO DA FAST ICA NAS AMOSTRAS DE VARIÁVEIS ALEATÓRIAS ----------------------------- ###

# Definição da função para a aplicação da Fast ICA nas amostras de veriáveis aleatórias.
def funcao_Fast_ICA(numero_janelamento, Matriz_Janelada_Dados):
    
    # Criação do objeto Fast ICA.
    ica = FastICA(n_components = numero_janelamento, random_state = 0)
    
    # A variável Matriz_S recebe a matriz das componentes independentes estimada.
    Matriz_S = ica.fit_transform(Matriz_Janelada_Dados)
    
    # Média dos dados de treino (para centralizar novas amostras).
    vetor_media = ica.mean_
    
    # A variável Matriz_W recebe a matriz de separação em componentes independentes do ICA.
    Matriz_W = ica.components_
    
    # A função retorna as variáveis Matriz_S, vetor_media, Matriz_W.
    return Matriz_S, vetor_media, Matriz_W

### ------------------------------------------------------------------------------------------------------------------------------ ###

"""n_ocupacao = 100
n_janelamento = 7
dados_ruidos = funcao_leitura_dados_ruidos(n_ocupacao)
Dados_Ruidos_Janelados = funcao_matriz_amostras_ruidos_janelamento(n_janelamento, dados_ruidos)

Matriz_S, ica, vetor_media, Matriz_W = funcao_Fast_ICA(n_janelamento, Dados_Ruidos_Janelados)

x_novo = np.array([320, 530, 340, 30, 25, 10, 230])

vetor_Ind = ica.transform(x_novo.reshape(1, -1))[0]
vetor_manual = (x_novo - ica.mean_) @ Matriz_W.T

print("transform():v", vetor_Ind)
print("manual:", vetor_manual)
print("Diferença:", np.abs(vetor_Ind - vetor_manual))

MI = funcao_matriz_informacao_mutua(n_janelamento, Dados_Ruidos_Janelados)

MI_total_percentual = funcao_informacao_mutua_total(MI)
print(MI_total_percentual)

MI_ICA = funcao_matriz_informacao_mutua(n_janelamento, Matriz_S)

MI_ICA_total_percentual = funcao_informacao_mutua_total(MI_ICA)
print(MI_ICA_total_percentual)"""
