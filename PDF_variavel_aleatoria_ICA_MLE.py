# Universidade do Estado do Rio de Janeiro - UERJ.
# Instituto Politécnico - IPRJ.
# Programa de Pós-graduação em Modelagem Computacional - PPGMC - Doutorado.
# EXPERIMENTO ATLAS - Reconstrução de sinal pelo método baseado no Estimador de Máxima Verossimilhança (Maximum Likelihood Estimator - MLE) com pré-processamento por Análise de Componentes Independentes (Independent Component Analysis - ICA).
# Autor: Guilherme Barroso Morett.
# Data: 22 de novembro de 2025.

# Objetivo do código: construção da função de densidade de probabilidade de uma variável aleatória (Probability Density Function - PDF) marginal ou conjunta.

""" 

Organização do código:

Funções presentes:

1) Função para obter a função de densidade de probabilidade (PDF) marginal discreta (avaliada nos pontos centrais dos bins) para a construção do histograma de uma variável aleatória.
Entrada: vetor de amostras janeladas da variável aleatória.
Saída: vetor que contém os valores centrais de cada bin e o vetor com as probabilidades correspondentes.

2) Função para calcular a função de densidade de probabilidade (PDF) marginal de uma variável aleatória em qualquer ponto x.
Entrada: valor do ponto x, vetor que contém os valores centrais de cada bin e o vetor com as probabilidades correspondentes.
Saída: valor interpolado da PDF em x. 

3) Função para calcular a função de densidade de probabilidade (PDF) conjunta de duas variáveis aleatórias.
Entrada: vetores das amostras janeladas das respectivas variáveis aleatórias.
Saída: matrizes com os pontos centrais de cada bin e das probabilidades conjuntas correspondentes.

4) Função para calcular a função de densidade de probabilidade (PDF) conjunta de duas variáveis aleatórias em qualquer ponto (x1, x2).
Entrada: valor de x1, valor de x2, vetor que contém os valores centrais de cada bin para a primeira variável aleatória, vetor que contém os valores centrais de cada bin para a segunda variável aleatória, matriz da PDF conjunta normalizada.
Saída: valor interpolado da PDF no ponto (x1, x2).

5) Função para obter a PDF marginal interpolada de variáveis aleatórias.
Entrada: matriz janelada de dados.
Saída: lista com o objeto interpolador das variáveis aleatórias ordenadas.

6) Função para obter a PDF conjunta interpolada de variáveis aleatórias.
Entrada: matriz janelada de dados.
Saída: lista com o objeto interpolador das variáveis aleatórias ordenadas.

"""

# Importação de bibliotecas.
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.interpolate import RectBivariateSpline
from leitura_dados_ruidos_ICA_MLE import *

### --------------- 1) FUNÇÃO PARA OBTER A PDF DE UMA VARIÁVEL ALEATÓRIA PARA A CONSTRUÇÃO DO HISTOGRAMA ---------------------- ###

# Definição da função para obter a PDF de uma variável aleatória para a construção do histograma.
def funcao_valores_discretos_PDF_marginal(vetor_X):
    
    # A variável valor_numero_amostras_X recebe a quantidade de amostras da variável aleatória.
    valor_numero_amostras_X = len(vetor_X)
    
    # A variavel valor_minimo_X recebe o valor mínimo do vetor vetor_X.
    valor_minimo_X = np.min(vetor_X) 
    
    # A variavel valor_maximo_X recebe o valor máximo do vetor vetor_X.
    valor_maximo_X = np.max(vetor_X) 
    
    # A variável valor_numero_bins armazena a quantidade de bins adotados, ou seja o número de retângulos presentes no histograma.
    valor_numero_bins = 100
    
    # A variável valor_largura_bins correponde a largura de cada bin.
    valor_largura_bin = (valor_maximo_X-valor_minimo_X) / valor_numero_bins
    
    # A lista_numero_elementos_bins é definida inicialmente como nula.
    lista_numero_elementos_bins = [0 for indice_bin in range(valor_numero_bins)]
    
    # Para cada amostra no vetor da variavel aleatória.
    for valor_amostra in vetor_X:
        
        # Centralização do valor da amostra para que comece em zero.
        valor_amostra_centralizado = valor_amostra-valor_minimo_X
        
        # Cálculo do índice do bin que corresponde aquele elemento (endereço do bin).
        indice_elemento_bin = int((valor_amostra_centralizado) / valor_largura_bin)
        
        # Caso o índice do bin seja igual ao número total de bins.
        if indice_elemento_bin == valor_numero_bins:
            
            # Correção para que o índice correponde ao último bin.
            indice_elemento_bin -= 1
           
        # Acréscimo unitário na lista em que cada elemento corresponde a quantidade presente em cada bin de maneira ordenada. 
        lista_numero_elementos_bins[indice_elemento_bin] += 1
        
    # A variável vetor_numero_elementos_bin converte a lista_numero_elementos_bin para o tipo array.
    vetor_numero_elementos_bin = np.array(lista_numero_elementos_bins)
    
    # A variável vetor_X_PDF recebe o vetor_numero_elementos_bin normalizado pela área (Número de amostras vezes a largura do bin).
    vetor_X_PDF_histograma = vetor_numero_elementos_bin*(1 / (valor_numero_amostras_X * valor_largura_bin))
    
    # Obs.: os valores presentes no vetor_X_PDF_histograma correpondem ao valores centro de cada bin.
    
    # A variável vetor_centro_bins_histograma armazena cada valor do centro dos bins.
    vetor_centro_bins_histograma =  np.linspace(valor_minimo_X + valor_largura_bin / 2, valor_maximo_X - valor_largura_bin / 2, valor_numero_bins)
    
    # A função retorna as variáveis vetor_centro_bins_histograma e vetor_X_PDF_histograma
    return vetor_centro_bins_histograma, vetor_X_PDF_histograma

### --------------------------------------------------------------------------------------------------------------------------- ###

### ------------------------------------ 2) CÁLCULO DA PDF MARGINAL EM QUALQUER PONTO x --------------------------------------- ###

# Definição da função para avaliar a PDF marginal que qualquer ponto x.
def funcao_interpolacao_variavel_aleatoria_PDF_marginal(vetor_centro_bins_histograma, vetor_X_PDF_histograma):
    
    # Criação do interpolador do spline cúbico.
    PDF_interpolador_spline_cubico = CubicSpline(vetor_centro_bins_histograma, vetor_X_PDF_histograma, bc_type = 'natural', extrapolate = False)
    
    # Obs.: bc = 'natural' determina a condição natural nas extremidades, ou seja, a segunda derivada igual a zero. O argumento extrapolate = False faz com que os pontos avaliados fora do intervalo retornem como NaN.
    
    # A função retorna a variável PDF_interpolador_spline_cubico.
    return PDF_interpolador_spline_cubico

### --------------------------------------------------------------------------------------------------------------------------- ###

### ---------- 3) FUNÇÃO PARA OBTER A PDF CONJUNTA DE VARIÁVEIS ALEATÓRIAS PARA A CONSTRUÇÃO DO HISTOGRAMA 3D ----------------- ###

# Definição da função para obter a PDF conjunta de duas variáveis aleatórias para a construção do histograma tridimensional.
def funcao_valores_discretos_PDF_conjunta(vetor_X1, vetor_X2):
    
    # A variável valor_numero_bins_X1 recebe a quantidade de bins para a primeira variável aleatória.
    valor_numero_bins_X1 = 100
    
    # A variável valor_numero_bins_X2 recebe a quantidade de bins para a segunda variável aleatória.
    valor_numero_bins_X2 = 100
    
    # Número total de amostras (o valor é igual para ambas as variáveis aleatórias).
    valor_numero_amostras = len(vetor_X1)
    
    # A variável valor_minimo_X1 recebe o valor mínimo da primeira variável aleatória.
    valor_minimo_X1 = np.min(vetor_X1)
    
    # A variável valor_maximo_X1 recebe o valor máximo da primeira variável aleatória.
    valor_maximo_X1 = np.max(vetor_X1)
    
    # A variável valor_minimo_X2 recebe o valor mínimo da segunda variável aleatória.
    valor_minimo_X2 = np.min(vetor_X2)
    
    # A variável valor_maximo_X2 recebe o valor máximo da segunda variável aleatória.
    valor_maximo_X2 = np.max(vetor_X2)
    
    # Cálculo da largura do bin da primeira variável aleatória.
    valor_largura_bin_X1 = (valor_maximo_X1-valor_minimo_X1) / valor_numero_bins_X1
    
    # Cálculo da largura do bin da segunda variável aleatória.
    valor_largura_bin_X2 = (valor_maximo_X2-valor_minimo_X2) / valor_numero_bins_X2
    
    # A matriz de elementos de cada elemento é inicialmente inicializada como sendo nula.
    Matriz_Numero_Elementos_Bins = np.zeros((valor_numero_bins_X1, valor_numero_bins_X2))
    
    # Criação de pares dos valores da primeira e segunda variável aleatória, respectivamente.
    vetor_pares_X = zip(vetor_X1, vetor_X2)
    
    # Percorre cada par de valores das variáveis aleatórias.
    for valor_amostra1, valor_amostra2 in vetor_pares_X:
        
        # Centralização do valor da amostra da primeira variável aleatória.
        valor_amostra1_centralizada = valor_amostra1 - valor_minimo_X1
        
        # Centralização do valor da amostra da segunda variável aleatória.
        valor_amostra2_centralizada = valor_amostra2 - valor_minimo_X2
        
        # Cálculo do índice do bin que corresponde a amostra da primeira variável aleatória.
        indice_elemento_bin_amostra1 = int((valor_amostra1_centralizada) / valor_largura_bin_X1)
        
        # Cálculo do índice do bin que corresponde a amostra da segunda variável aleatória.
        indice_elemento_bin_amostra2 = int((valor_amostra2_centralizada)/valor_largura_bin_X2)
        
        # Caso o índice do bin da primeira variável aleatória seja igual ao número total de bins.
        if indice_elemento_bin_amostra1 == valor_numero_bins_X1:
            
            # Correção para que o índice correponde ao último bin.
            indice_elemento_bin_amostra1 -= 1
            
        # Caso o índice do bin da segunda variável aleatória seja igual ao número total de bins.
        if indice_elemento_bin_amostra2 == valor_numero_bins_X2:
            
            # Correção para que o índice correponde ao último bin.
            indice_elemento_bin_amostra2 -= 1
            
        # Incremento unitário no bin associado aos indíces de ambas as variáveis aleatórias.
        Matriz_Numero_Elementos_Bins[indice_elemento_bin_amostra1, indice_elemento_bin_amostra2] += 1
        
    # Normalização da função de probabilidade (PDF) conjunta pelo volume de cada bin.
    Matriz_PDF_Conjunta_Normalizada = (Matriz_Numero_Elementos_Bins) / (valor_numero_amostras * valor_largura_bin_X1 * valor_largura_bin_X2)
        
    # Construção do vetor do ponto central de cada bin da primeira variável aleatória.
    vetor_centro_bins_X1 = np.linspace(valor_minimo_X1 + valor_largura_bin_X1 / 2, valor_maximo_X1 - valor_largura_bin_X1 / 2, valor_numero_bins_X1)
        
    # Construção do vetor do ponto central de cada bin da segunda variável aleatória.
    vetor_centro_bins_X2 = np.linspace(valor_minimo_X2 + valor_largura_bin_X2 / 2, valor_maximo_X2 - valor_largura_bin_X2 / 2, valor_numero_bins_X2)
        
    # Criação de duas matrizes correspondentes aos pontos centrais dos bins das variaéis aleatórias (grade ou malha).
    Matriz_Posicao_Centro_Bins_X1, Matriz_Posicao_Centro_Bins_X2 = np.meshgrid(vetor_centro_bins_X1,  vetor_centro_bins_X2, indexing = 'ij')
        
    # Correção dos erros numéricos da soma.
    valor_area_total = np.sum(Matriz_PDF_Conjunta_Normalizada) * valor_largura_bin_X1 * valor_largura_bin_X2
    Matriz_PDF_Conjunta_Normalizada /= valor_area_total
        
    # A função retorna as variáveis Matriz_Posicao_Centro_Bins_X1, Matriz_Posicao_Centro_Bins_X2 , Matriz_PDF_Conjunta_Normalizada, vetor_centro_bins_X1 e vetor_centro_bins_X2. 
    return Matriz_Posicao_Centro_Bins_X1, Matriz_Posicao_Centro_Bins_X2 , Matriz_PDF_Conjunta_Normalizada, vetor_centro_bins_X1, vetor_centro_bins_X2 
    
### --------------------------------------------------------------------------------------------------------------------------- ###

### --------------------------------- 4) CÁLCULO DA PDF CONJUNTA EM QUALQUER PONTO (x1, x2) ----------------------------------- ###

# Definição da função para avaliar a PDF connjuta em qualquer ponto (x1, x2).
def funcao_interpolacao_variavel_aleatoria_PDF_conjunta(vetor_centro_bins_X1, vetor_centro_bins_X2, Matriz_PDF_Conjunta_Normalizada): 

    # Criação do spline cúbico bidimensional.
    PDF_interpolador_spline_cubico_bidimensional = RectBivariateSpline(vetor_centro_bins_X1, vetor_centro_bins_X2, Matriz_PDF_Conjunta_Normalizada)
    
    # A função retorna a variável PSD_interpolador_spline_cubico_bidimensional.
    return PDF_interpolador_spline_cubico_bidimensional

### --------------------------------------------------------------------------------------------------------------------------- ###

### ------------------------ 5) FUNÇÃO PARA OBTER A PDF MARGINAL INTERPOLADA DE VARIÁVEIS ALEATÓRIAS -------------------------- ###

# Definição da função para obter a PDF marginal interpolada de variáveis aleatórias.
def funcao_PDF_marginal_variaveis_aleatorias(Matriz_Janelada_Dados):
    
    # A variável numero_X retorna a quantidade de variáveis aleatórias.
    numero_X = Matriz_Janelada_Dados.shape[1]
    
    # O vetor vetor_dados_interpolador_PDF_marginal é inicializado como nulo e do tipo objeto.
    vetor_dados_interpolador_PDF_marginal = np.empty(numero_X, dtype = object)
    
    # Para o índice indice_X de zero até o número de variáveis aleatórias.
    for indice_X in range(numero_X):
        
        # A variável vetor_X recebe a coluna de índice indice_X da matriz Matriz_Janelada_Dados.
        vetor_X = Matriz_Janelada_Dados[:, indice_X]
        
        # As variavíes vetor_centro_bins_histograma e vetor_X_PDF_histogrma recebem os valores de retorno da função funcao_valores_discretos_PDF_marginal.
        vetor_centro_bins_histograma, vetor_X_PDF_histograma = funcao_valores_discretos_PDF_marginal(vetor_X)
        
        # A variável objeto_interpolador_PDF_marginal recebe o valor de retorno da função funcao_interpolacao_variavel_aleatoria_PDF_marginal.
        objeto_interpolador_PDF_marginal = funcao_interpolacao_variavel_aleatoria_PDF_marginal(vetor_centro_bins_histograma, vetor_X_PDF_histograma)
        
        # A varáivel objeto_interpolador_PDF_marginal é armazenada no vetor vetor_dados_interpolador_PDF_marginal no índice indice_X.
        vetor_dados_interpolador_PDF_marginal[indice_X] = objeto_interpolador_PDF_marginal
    
    # A função retorna o vetor vetor_dados_interpolador_PDF_marginal.
    return vetor_dados_interpolador_PDF_marginal

### --------------------------------------------------------------------------------------------------------------------------- ###

### ----------------------------- 6) FUNÇÃO PARA OBTER A PDF CONJUNTA DE VARIÁVEIS ALEATÓRIAS --------------------------------- ###

# Definição da função para obter a PDF conjunta interpolada de variáveis aleatórias.
def funcao_PDF_conjunta_variaveis_aleatorias(Matriz_Janelada_Dados):
    
    # A variável numero_X retorna a quantidade de variáveis aleatórias.
    numero_X = Matriz_Janelada_Dados.shape[1]
    
     # A matriz Matriz_Dados_Interpolador_PDF_Conjunta é inicializada como nula e do tipo objeto.
    Matriz_Dados_Interpolador_PDF_Conjunta = np.empty((numero_X, numero_X), dtype = object)
    
    # Para o índice indice_X1 de zero até o número de variáveis aleatórias.
    for indice_X1 in range(numero_X):
        
        # Para o índice indice_X2 de zero até o número de variáveis aleatórias.
        for indice_X2 in range(numero_X):
            
            # A variável vetor_X1 recebe a coluna de índice indice_X1 da matriz Matriz_Janelada_Dados.
            vetor_X1 = Matriz_Janelada_Dados[:, indice_X1]
            
            # A variável vetor_X2 recebe a coluna de índice indice_X2 da matriz Matriz_Janelada_Dados.
            vetor_X2 = Matriz_Janelada_Dados[:, indice_X2]
            
            # As variáveis Matriz_PDF_Conjunta_Normalizada, vetor_centro_bins_X1 e vetor_centro_bins_X2 recebem os respectivos valores de retorno da função funcao_valores_discretos_PDF_conjunta.
            _, _, Matriz_PDF_Conjunta_Normalizada, vetor_centro_bins_X1, vetor_centro_bins_X2 = funcao_valores_discretos_PDF_conjunta(vetor_X1, vetor_X2)
            
            # A variável objeto_interpolador_PDF_conjunta recebe o valor de retorno da variável funcao_interpolacao_variavel_aleatoria_PDF_conjunta.
            objeto_interpolador_PDF_conjunta = funcao_interpolacao_variavel_aleatoria_PDF_conjunta(vetor_centro_bins_X1, vetor_centro_bins_X2, Matriz_PDF_Conjunta_Normalizada)
            
            # O elemento de índices indice_X1 e indice_X2 da matriz Matriz_Dados_Interpolador_PDF_Conjunta recebe o objeto_interpolador_PDF_conjunta.
            Matriz_Dados_Interpolador_PDF_Conjunta[indice_X1, indice_X2] = objeto_interpolador_PDF_conjunta
    
    # A função retorna a variável Matriz_Dados_Interpolador_PDF_Conjunta.
    return Matriz_Dados_Interpolador_PDF_Conjunta

### ------------------------------------------------------------------------------------------------------------------------------ ###

### ------------------------------- 7) FUNÇÃO PARA CALCULAR O VETOR DE PROBABILIDADE DAS AMOSTRAS DE RUÍDOS ---------------------- ###

# Definição da função para calcular o vetor de probabilidade das amostras de ruídos.
def funcao_vetor_probabilidade_ruidos(vetor_ruidos_descorrelacionado, vetor_dados_interpolador_PDF_marginal):

    # A varíavel numero_elementos_ruidos armazena a quantidade de elementos presentes no vetor vetor_ruidos_descorrelacionado.
    numero_elementos_ruidos = len(vetor_ruidos_descorrelacionado)
    
    # Criação de vetor numpy para armazenar a probabilidade marginal calculada.
    vetor_probabilidade_ruidos = np.zeros(numero_elementos_ruidos)
    
    # Para índice indice_elemento_ruido de zero até o número de elemento do vetor de ruídos.
    for indice_elemento_ruido in range(numero_elementos_ruidos):
        
        # A variavél valor_ruido recebe o elemento de índice indice_elemento_ruido do vetor vetor_ruidos_descorrelacionado.
        valor_ruido = vetor_ruidos_descorrelacionado[indice_elemento_ruido]
        
        # Cálculo da probabilidade do ruído e armazena no vetor vetor_probabilidade_ruidos.
        vetor_probabilidade_ruidos[indice_elemento_ruido] = vetor_dados_interpolador_PDF_marginal[indice_elemento_ruido](valor_ruido)
        
    # Substitui os elementos NaN to vetor vetor_probabilidade_ruidos em zeros.
    vetor_probilidades_ruidos_sem_nan = np.nan_to_num(vetor_probabilidade_ruidos, nan = 0.0)
    
    # A função retorna a variável vetor_probilidades_ruidos_sem_nan.
    return vetor_probilidades_ruidos_sem_nan

### ------------------------------------------------------------------------------------------------------------------------------ ###

