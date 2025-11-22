# Universidade do Estado do Rio de Janeiro - UERJ.
# Instituto Politécnico - IPRJ.
# Programa de Pós-graduação em Modelagem Computacional - PPGMC - Doutorado.
# EXPERIMENTO ATLAS - Reconstrução de sinal pelo método baseado no Estimador de Máxima Verossimilhança (Maximum Likelihood Estimator - MLE) com pré-processamento por Análise de Componentes Independentes (Independent Component Analysis - ICA).
# Autor: Guilherme Barroso Morett.
# Data: 22 de novembro de 2025.

# Objetivo do código: valores da função pulso de referência e sua derivada de acordo com o janelamento.

"""

Organização do código:

Obs.: os valores da função pulso de referência, assim como sua derivada foram calculados numericamente em outro código.

Funções presentes:

1) Função para a definição do vetor pulso de referência.
Entrada: número de janelamento.
Saída: vetor pulso de referência para cada instante de tempo de acordo com o janelamento.

2) Função para a definição do vetor da derivada temporal do pulso de referência.
Entrada: número de janelamento.
Saída: vetor da derivada temporal do pulso de referência para cada instante de tempo de acordo com o janelamento.

"""

# Importação da biblioteca.
import numpy as np

### --------------------------------------- 1) FUNÇÃO PARA O PULSO DE REFERÊNCIA ---------------------------------------------- ###

# Definição da função para a construção do vetor do pulso de referência do sinal de acordo com o janelamento.
def funcao_pulso_referencia(numero_janelamento): 
    
    # Criação das variáveis que armazenam os valores dos pulsos de referência para cada instante de tempo.
    h_tm225 = 0.0 # t = -225,0 ns
    h_tm200 = 0.0 # t = -220,0 ns
    h_tm175 = 0.0 # t = -175,0 ns
    h_tm150 = 0.0 # t = -150,0 ns
    h_tm125 = 0.0 # t = -125,0 ns
    h_tm100 = 0.0 # t = -100,0 ns
    h_tm75 = 2.304e-05 # t = -75,0 ns
    h_tm50 = 0.0172264 # t = -50,0 ns
    h_tm25 = 0.452445 # t = -25,0 ns
    h_t0 = 1.0 # t = 0,0 ns
    h_tM25 = 0.563307 # t = 25,0 ns
    h_tM50 = 0.149335 # t = 50,0 ns
    h_tM75 = 0.0423598 # t = 75,0 ns
    h_tM100 = 0.00480767 # t = 100,0 ns
    h_tM125 = 0.0 # t = 125,0 ns
    h_tM150 = 0.0 # t = 150,0 ns
    h_tM175 = 0.0 # t = 175,0 ns
    h_tM200 = 0.0 # t = 200,0 ns
    h_tM225 = 0.0 # t = 225,0 ns
    
    # Construção do vetor da função pulso de referência de acordo com o janelamento escolhido.
       
    if numero_janelamento == 7:
        
        vetor_pulso_referencia = np.array([h_tm75, h_tm50, h_tm25, h_t0, h_tM25, h_tM50, h_tM75])
        
    elif numero_janelamento == 9:
        
        vetor_pulso_referencia = np.array([h_tm100, h_tm75, h_tm50, h_tm25, h_t0, h_tM25, h_tM50, h_tM75, h_tM100])
        
    elif numero_janelamento == 11:
        
        vetor_pulso_referencia = np.array([h_tm125, h_tm100, h_tm75, h_tm50, h_tm25, h_t0, h_tM25, h_tM50, h_tM75, h_tM100, h_tM125])
        
    elif numero_janelamento == 13:
        
        vetor_pulso_referencia = np.array([h_tm150, h_tm125, h_tm100, h_tm75, h_tm50, h_tm25, h_t0, h_tM25, h_tM50, h_tM75, h_tM100, h_tM125, h_tM150])
        
    elif numero_janelamento == 15:
        
        vetor_pulso_referencia = np.array([h_tm175, h_tm150, h_tm125, h_tm100, h_tm75, h_tm50, h_tm25, h_t0, h_tM25, h_tM50, h_tM75, h_tM100, h_tM125, h_tM150, h_tM175])   

    elif numero_janelamento == 17:
        
        vetor_pulso_referencia = np.array([h_tm200, h_tm175, h_tm150, h_tm125, h_tm100, h_tm75, h_tm50, h_tm25, h_t0, h_tM25, h_tM50, h_tM75, h_tM100, h_tM125, h_tM150, h_tM175, h_tM200]) 
        
    elif numero_janelamento == 19:
        
        vetor_pulso_referencia = np.array([h_tm225, h_tm200, h_tm175, h_tm150, h_tm125, h_tm100, h_tm75, h_tm50, h_tm25, h_t0, h_tM25, h_tM50, h_tM75, h_tM100, h_tM125, h_tM150, h_tM175, h_tM200, h_tM225])     

    # A função retorna o vetor do pulso de referência.
    return vetor_pulso_referencia

### --------------------------------------------------------------------------------------------------------------------------- ###

### ------------------------------- 2) FUNÇÃO PARA A DERIVADA DO PULSO DE REFERÊNCIA ------------------------------------------ ###

# Definição da função para a construção do vetor da derivada do pulso de referência do sinal de acordo com o janelamento.
def funcao_derivada_pulso_referencia(numero_janelamento):
    
    # Criação das variáveis que armazenam os valores das derivadas dos pulsos de referência para cada instante de tempo.
    dh_tm225 = 0.0 # t = -225,0 ns
    dh_tm200 = 0.0 # t = -220,0 ns
    dh_tm175 = 0.0 # t = -175,0 ns
    dh_tm150 = 0.0 # t = -150,0 ns
    dh_tm125 = 0.0 # t = -125,0 ns
    dh_tm100 = 0.0 # t = -100,0 ns
    dh_tm75 = 5.472e-05 # t = -75,0 ns
    dh_tm50 = 0.0036703166666666675 # t = -50,0 ns
    dh_tm25 = 0.031080499999999955 # t = -25,0 ns
    dh_t0 = 1.666666668009853e-07 # t = 0,0 ns
    dh_tM25 = -0.024345499999999964 # t = 25,0 ns
    dh_tM50 = -0.008006833333333371 # t = 50,0 ns
    dh_tM75 = -0.0024333666666666635 # t = 75,0 ns
    dh_tM100 = -0.0005361350000000002 # t = 100,0 ns
    dh_tM125 = -0.00215426 # t = 125,0 ns
    dh_tM150 = 0.0 # t = 150,0 ns
    dh_tM175 = 0.0 # t = 175,0 ns
    dh_tM200 = 0.0 # t = 200,0 ns
    dh_tM225 = 0.0 # t = 225,0 ns
    
    # Construção do vetor da derivada da função pulso de referência de acordo com o janelamento escolhido.
    
    if numero_janelamento == 7:
        
        vetor_derivada_pulso_referencia = np.array([dh_tm75, dh_tm50, dh_tm25, dh_t0, dh_tM25, dh_tM50, dh_tM75])
        
    elif numero_janelamento == 9:
        
        vetor_derivada_pulso_referencia = np.array([dh_tm100, dh_tm75, dh_tm50, dh_tm25, dh_t0, dh_tM25, dh_tM50, dh_tM75, dh_tM100])
        
    elif numero_janelamento == 11:
        
        vetor_derivada_pulso_referencia = np.array([dh_tm125, dh_tm100, dh_tm75, dh_tm50, dh_tm25, dh_t0, dh_tM25, dh_tM50, dh_tM75, dh_tM100, dh_tM125])
        
    elif numero_janelamento == 13:
        
        vetor_derivada_pulso_referencia = np.array([dh_tm150, dh_tm125, dh_tm100, dh_tm75, dh_tm50, dh_tm25, dh_t0, dh_tM25, dh_tM50, dh_tM75, dh_tM100, dh_tM125, dh_tM150])
        
    elif numero_janelamento == 15:
        
        vetor_derivada_pulso_referencia = np.array([dh_tm175, dh_tm150, dh_tm125, dh_tm100, dh_tm75, dh_tm50, dh_tm25, dh_t0, dh_tM25, dh_tM50, dh_tM75, dh_tM100, dh_tM125, dh_tM150, dh_tM175])   

    elif numero_janelamento == 17:
        

        vetor_derivada_pulso_referencia = np.array([dh_tm200, dh_tm175, dh_tm150, dh_tm125, dh_tm100, dh_tm75, dh_tm50, dh_tm25, dh_t0, dh_tM25, dh_tM50, dh_tM75, dh_tM100, dh_tM125, dh_tM150, dh_tM175, dh_tM200]) 
        
    elif numero_janelamento == 19:
        
        vetor_derivada_pulso_referencia = np.array([dh_tm225, dh_tm200, dh_tm175, dh_tm150, dh_tm125, dh_tm100, dh_tm75, dh_tm50, dh_tm25, dh_t0, dh_tM25, dh_tM50, dh_tM75, dh_tM100, dh_tM125, dh_tM150, dh_tM175, dh_tM200, dh_tM225])     

    # A função retorna a derivada do vetor do pulso de referência.
    return vetor_derivada_pulso_referencia
    
### --------------------------------------------------------------------------------------------------------------------------- ###   