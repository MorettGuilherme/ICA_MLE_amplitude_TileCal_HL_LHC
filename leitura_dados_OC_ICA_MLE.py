# Universidade do Estado do Rio de Janeiro - UERJ.
# Instituto Politécnico - IPRJ.
# Programa de Pós-graduação em Modelagem Computacional - PPGMC - Doutorado.
# EXPERIMENTO ATLAS - Reconstrução de sinal pelo método baseado no Estimador de Máxima Verossimilhança (Maximum Likelihood Estimator - MLE) com pré-processamento por Análise de Componentes Independentes (Independent Component Analysis - ICA).
# Autor: Guilherme Barroso Morett.
# Data: 22 de novembro de 2025.

# Objetivo do código: realização da leitura dos dados de ocupação no formato free running.

""" 

Organização do código:

Leitura dos dados de entrada de acordo com o janelamento desejado.
Os dados de entrada das ocupações no formato de arquivo texto (txt) contém informações sobre os sinais (ADC Count), a amplitude de referência (ADC Count), a fase de referência (ns) e ruído eletrônico (ADC Count).
O valor de referência considerado para o pedestal foi de 30 ADC Count.

Funções presentes:

1) Função para a leitura dos dados de ocupação.
Entrada: número de ocupação.
Saída: matriz dos dados de ocupação.

2) Função para a retirada do pedestal dos dados de sinais.
Entrada: matriz dos dados de ocupação.
Saída: matriz dos dados de ocupação sem o valor do pedestal na coluna de sinais.

3) Função para a obtenção dos vetores de sinais, amplitude e fase de referência.
Entrada: matriz dos dados de ocupação.
Saída: vetores de sinais, amplitude e fase de referência.

4) Função para obter a matriz janelada de amostras de sinais.
Entrada: número de janelamento, número de amostras e o vetor de sinais.
Saída: matriz janelada de amostras de sinais.

5) Função para obter o vetor janelado de parâmetro de referência.
Entrada: número de janelamento, número de amostras e o vetor de parâmetro de referência.
Saída: vetor janelado de parâmetro de referência.

6) Função para separação em dados de treino e teste.
Entrada: matriz janelada com os dados (pode ser vetor também).
Saída: matrizes janeladas de treino e teste, respectivamente.

"""

# Importação das bibliotecas.
import numpy as np
import os

### ------------------------------ 1) FUNÇÃO PARA A LEITURA DOS DADOS DE OCUPAÇÃO --------------------------------------------- ###

# Definição da função para a leitura dos dados de ocupação no formato free running.
def funcao_leitura_dados_ocupacao(numero_ocupacao):

    # Nome da pasta em que se encontra o arquivo de entrada das ocupações.
    pasta_dados_ocupacao = "Dados_OC_Free_Running"

    # Nome do arquivo de entrada das ocupações.
    arquivo_dados_ocupacao = f"OC_{numero_ocupacao}.txt"

    # O caminho para o arquivo de entrada das ocupações.
    caminho_arquivo_dados_ocupacao = os.path.join(pasta_dados_ocupacao, arquivo_dados_ocupacao)

    # Caso o caminho especificado exista.
    if os.path.exists(caminho_arquivo_dados_ocupacao):
    
        # Abre o aquivo de entrada no modo leitura.
        with open(caminho_arquivo_dados_ocupacao, "r") as arquivo_entrada_ocupacoes:
        
            # Armazena os dados na variável Matriz_Dados_OC.
            Matriz_Dados_OC = np.array(np.loadtxt(arquivo_entrada_ocupacoes, skiprows = 1, dtype = 'double', delimiter = ','))
 
    # Caso contrário.       
    else:
    
        # Impressão de mensagem que o arquivo de entrada não existe.
        print(f"O arquivo {arquivo_dados_ocupacao} não existe na pasta {pasta_dados_ocupacao}.")

    # Obs.: da forma que o programa está escrito, os arquivos de entrada devem estar em uma pasta em que está o código do programa.
    # Caso deseja-se alterar isso basta mudar o endereço do arquivo.
    
    # No caso do ICA com MLE são utilizadas 100000 amostras de sinais.
    
    # A variável numero_amostras recebe a quantidade de amostras consideradas.
    numero_amostras = 100000
    
    # A Matriz_Dados_OC é reduzida para 100000 amostras.
    Matriz_Dados_OC = Matriz_Dados_OC[: numero_amostras, :]
    
    # A função retorna a matriz Matriz_Dados_OC.
    return Matriz_Dados_OC

### --------------------------------------------------------------------------------------------------------------------------- ###

### ------------------------------ 2) FUNÇÃO PARA A RETIRADA DO PEDESTAL DOS PULSOS DE SINAIS --------------------------------- ###

# Definição da função para a retirada do pedestal dos dados de sinais.
def funcao_retirada_pedestal(Matriz_Dados_Ocupacao):

    # A variável numero_linhas_Matriz_Dados_Ocupacao armazena a quantidade de linhas da matriz Matriz_Dados_Ocupacao.
    numero_linhas_Matriz_Dados_Ocupacao = len(Matriz_Dados_Ocupacao)

    # Construção de uma lista em que a coluna unitária corresponde ao pulsos de sinais do arquivo de entrada.
    Lista_Matriz_Pedestal = [[0, 1, 0, 0, 0] for i in range(numero_linhas_Matriz_Dados_Ocupacao)]

    # Conversão da lista para o tipo numpy array.
    Matriz_Pedestal = np.array(Lista_Matriz_Pedestal)

    # Definição do valor do pedestal.
    valor_pedestal = 30

    # Matriz_Pedestal é uma matriz em que a coluna não nula está associada aos pulsos de sinais do arquivo de entrada.
    Matriz_Pedestal = valor_pedestal * Matriz_Pedestal

    # Subtração do pedestal dos valores dos pulsos de sinais e armazenamento na matriz Matriz_Dados_Ocupacao_Sem_Pedestal.
    Matriz_Dados_Ocupacao_Sem_Pedestal =  Matriz_Dados_Ocupacao-Matriz_Pedestal
    
    # A função retorna a Matriz_Dados_Ocupacao_Sem_Pedestal.
    return Matriz_Dados_Ocupacao_Sem_Pedestal

### --------------------------------------------------------------------------------------------------------------------------- ###

### -------------------- 3) FUNÇÃO PARA A OBTENÇÃO DOS VETORES DE SINAIS, AMPLITUDE E FASE DE REFERÊNCIA ---------------------- ###

# Definição da função que separa o vetor de sinais e os parâmetros de referência.
def funcao_vetor_sinais_e_parametro_referencia(Matriz_Dados_Ocupacao):

    # A variável indice_sinais armazena o índice da coluna que contém os sinais.
    indice_sinais = 1
    
    # A variável indice_amplitude_referencia armazena o índice da coluna que contém as amplitudes de referência.
    indice_amplitude_referencia = 2
    
    # A variável indice_fase_referencia armazena o índice da coluna que contém as fases de referência.
    indice_fase_referencia = 3

    # Definição do vetor de sinais.
    vetor_sinais = Matriz_Dados_Ocupacao[:, indice_sinais]

    # Definição do vetor que contém os valores de referência para a amplitude.
    vetor_amplitude_referencia = Matriz_Dados_Ocupacao[:, indice_amplitude_referencia]
    
    # Definição do vetor que contém os valores de referência para a fase.
    vetor_fase_referencia = Matriz_Dados_Ocupacao[:, indice_fase_referencia]
    
    # A função retorna os vetores de sinais, amplitude de referência e a fase de referência.
    return vetor_sinais, vetor_amplitude_referencia, vetor_fase_referencia

### --------------------------------------------------------------------------------------------------------------------------- ###

### -------------------- 4) FUNÇÃO PARA A CONSTRUÇÃO DA MATRIZ DE AMOSTRAS DE SINAIS JANELADA --------------------------------- ###

# Definição da função para a construção da matriz de amostras de sinais de acordo com o janelamento.
def funcao_matriz_amostras_sinais_janelamento(numero_janelamento, numero_amostras, vetor_sinais):

    # Criação da lista vazia Lista_Sinais.
    Lista_Sinais = []

    # Criação do índice j que inicialmente é atribuído como nulo.
    j = 0

    # Enquanto o índice j for menor ou igual ao número de amostras menos a quantidade de janelamento.
    while j <= (numero_amostras-numero_janelamento):

        # O dado especificado (uma lista que forma as linhas da matriz) é acrescentado a lista Lista_Sinais.
        Lista_Sinais.append(vetor_sinais[j : j+numero_janelamento])
        
        # Acréscimo unitário no índice j.
        j += 1

    # Conversão da lista Lista_Sinais para um array (matriz).   
    Matriz_Janelada_Sinais = np.array(Lista_Sinais)

    # A função retorna a matriz Matriz_Janelada_Sinais.
    return Matriz_Janelada_Sinais

### --------------------------------------------------------------------------------------------------------------------------- ###

### ------------------ 5) FUNÇÃO PARA A CONSTRUÇÃO DO VETOR DE PARÂMETRO DE REFERÊNCIA JANELADO ------------------------------- ###

# Definição da função para a construção do vetor de parâmetro de referência de acordo com o janelamento.
def funcao_vetor_parametro_referencia_janelado(numero_janelamento, numero_amostras, vetor_parametro_referencia):

    # Criação da lista vazia lista_parametro_referencia.
    lista_parametro_referencia = []

    # Definição do índice i.
    i = (numero_janelamento-1) // 2

    # Criação do índice k que inicialmente é atribuído como nulo.
    k = 0

    # Enquanto k for menor ou igual a quantidade de amostras menos o janelamento.
    while k <= (numero_amostras-numero_janelamento):
    
        # O dado especificado é acrescentado na lista lista_parametro_referencia. 
        lista_parametro_referencia.append(vetor_parametro_referencia[i])
    
        # Incremento unitário no índice i.
        i += 1
    
        # Incremento unitário no índice k.
        k += 1

    # Conversão da lista lista_parametro_referencia para um array (vetor).
    vetor_janelado_parametro_referencia = np.array(lista_parametro_referencia)

    # A função retorna o vetor vetor_janelado_parametro_referencia.
    return vetor_janelado_parametro_referencia

### --------------------------------------------------------------------------------------------------------------------------- ###

### ----------------------------- 6) FUNÇÃO PARA SEPARAÇÃO EM DADOS DE TREINO E DE TESTE -------------------------------------- ###

# Definição da função para a separação dos dados em treino e teste necessários para a construção do histograma.
def funcao_dados_treino_teste_histograma(Matriz_Janelada_Dados): 
    
    # Obs.: nesse caso está configurado para metade dos dados serem de treino e teste.
    # A variável Matriz_Janelada_Dados pode ser uma matriz ou um vetor também.
        
    # A variável numero_linhas_Matriz_Janelada_Dados recebe a quantidade de linhas da matriz Matriz_Janelada_Dados.
    numero_linhas_Matriz_Janelada_Dados = len(Matriz_Janelada_Dados)    
      
    # A variável indice_metade recebe a metade inteira da quantidade de linhas da matriz de dados.  
    indice_metade = numero_linhas_Matriz_Janelada_Dados // 2
    
    # Parcela dos dados de treino.    
    Matriz_Janelada_Dados_Treino = Matriz_Janelada_Dados[ : indice_metade]
       
    # Parcela dos dados de teste. 
    Matriz_Janelada_Dados_Teste = Matriz_Janelada_Dados[indice_metade : ]
              
    # A função retorna as matrizes janeladas de dados separadas na etapas de treino e teste, respectivamente.
    return Matriz_Janelada_Dados_Treino, Matriz_Janelada_Dados_Teste
        
### --------------------------------------------------------------------------------------------------------------------------- ###

