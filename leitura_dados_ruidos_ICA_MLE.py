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
Os dados de entrada dos ruídos no formato de arquivo texto (txt) contém informações sobre o ruído da eletrônica do sinal somado com o efeito de empilhamento para cada ocupação.
Obs.: na ocupação 0 só há o efeito do ruído da eletrônica do sinal somado com o valor constante do pedestal, porque não há empilhamento.

Funções presentes:

1) Função para a leitura dos dados de ruídos de acordo com a ocupação.
Entrada: número de ocupação.
Saída: vetor dos dados de ruídos.

2) Função para a organização dos dados de ruídos de acordo com o janelamento.
Entrada: número de janelamento e o vetor dos dados de ruídos.
Saída: matriz janelada dos dados de ruídos.

3) Função para separação em dados de treino e teste.
Entrada: matriz janelada com os dados de ruídos.
Saída: matriz janelada com os dados de ruídos para a etapa de treino e teste.

4) Função para a construção da matriz de covariância.
Entrada: matriz janelada com os dados de ruídos.
Saída: matriz de covariância dos dados de ruídos.

5) Função para a construção da matriz de covariância como identidade.
Entrada: matriz janelada com os dados de ruídos.
Saída: matriz de covariância igual a identidade.

6) Função para o cálculo da média das amostras de ruídos.
Entrada: matriz janelada de amostras de ruídos.
Saída: vetor com as amostras de ruídos.

"""

# Importação das bibliotecas.
import numpy as np
import os

### ------------------------------------- 1) FUNÇÃO PARA A LEITURA DOS DADOS DE RUÍDOS ---------------------------------------- ###

# Definição da função para a leitura dos dados de ruídos no formato free running.
def funcao_leitura_dados_ruidos(numero_ocupacao):

    # Nome da pasta em que se encontra o arquivo de entrada dos ruídos.
    pasta_dados_ruidos = "Dados_OC_Free_Running"

    # Nome do arquivo de entrada dos ruídos.
    arquivo_dados_ruidos = f"OC_{numero_ocupacao}.txt"

    # O caminho para esse arquivo de entrada dos ruídos.
    caminho_arquivo_dados_ruidos = os.path.join(pasta_dados_ruidos, arquivo_dados_ruidos)

    # Caso o caminho especificado exista.
    if os.path.exists(caminho_arquivo_dados_ruidos):
    
        # Abre o aquivo de entrada no modo leitura.
        with open(caminho_arquivo_dados_ruidos, "r") as arquivo_entrada_ruidos:
        
            # Armazena os dados na variável Matriz_Dados_Ocupacoes.
            Matriz_Dados_Ocupacoes = np.array(np.loadtxt(arquivo_entrada_ruidos, skiprows = 1, dtype = 'double', delimiter = ','))
 
    # Caso contrário.       
    else:
    
        # Impressão de mensagem que o arquivo de entrada não existe.
        print(f"O arquivo {arquivo_dados_ruidos} não existe na pasta {pasta_dados_ruidos}.")

    # Obs.: da forma que o programa está escrito, os arquivos de entrada devem estar em uma pasta em que está o código do programa.
    # Caso deseja-se alterar isso basta mudar o endereço do arquivo.
    
    # No caso do ICA com MLE são utilizadas 100000 amostras de sinais.
    
    # A variável numero_amostras recebe a quantidade de amostras consideradas.
    numero_amostras = 100000
    
    # A variável vetor_dados_ruidos é um vetor que corresponde a coluna dos dados de sinais empilhados.
    vetor_dados_ruidos = Matriz_Dados_Ocupacoes[:numero_amostras, 1]
    
    # A função retorna o vetor vetor_dados_ruidos.
    return vetor_dados_ruidos

### --------------------------------------------------------------------------------------------------------------------------- ###

### -------------------- 2) FUNÇÃO PARA A ORGANIZAÇÃO DOS DADOS DE RUÍDOS DE ACORDO COM O JANELAMENTO ------------------------- ###

# Definição da função para a construção da matriz de ruídos de acordo com o janelamento.
def funcao_matriz_amostras_ruidos_janelamento(numero_janelamento, vetor_dados_ruidos):

    # Criação da lista vazia Lista_Matriz_Janelada_Dados_Ruidos.
    Lista_Matriz_Janelada_Dados_Ruidos = []
    
    # A variável numero_elementos_vetor_dados_ruidos armazena a quantidade de elementos presente no vetor vetor_dados_ruidos.
    numero_elementos_vetor_dados_ruidos = len(vetor_dados_ruidos)

    # Criação do índice j que inicialmente é atribuído como nulo.
    j = 0

    # Enquanto o índice j for menor ou igual ao número de amostras menos a quantidade de janelamento.
    while j <= (numero_elementos_vetor_dados_ruidos-numero_janelamento):

        # O dado especificado (uma lista que forma as linhas da matriz) é acrescentado a lista Lista_Matriz_Janelada_Dados_Ruidos.
        Lista_Matriz_Janelada_Dados_Ruidos.append(vetor_dados_ruidos[j : j+numero_janelamento])
        
        # Acréscimo unitário no índice j.
        j += 1

    # Conversão da lista Lista_Matriz_Janelada_Dados_Ruidos para o tipo numpy array.   
    Matriz_Janelada_Dados_Ruidos = np.array(Lista_Matriz_Janelada_Dados_Ruidos)

    # A função retorna a matriz Matriz_Janelada_Dados_Ruidos.
    return Matriz_Janelada_Dados_Ruidos

### --------------------------------------------------------------------------------------------------------------------------- ###

### ------------------------ 3) FUNÇÃO PARA SEPARAÇÃO EM DADOS DE RUÍDOS DE TREINO E DE TESTE --------------------------------- ###

# Definição da função para a separação dos dados de ruídos em treino e teste.
def funcao_dados_ruidos_treino_teste_histograma(Matriz_Janelada_Dados_Ruidos):
    
    # A variável numero_linhas_Matriz_Janelada_Dados_Ruidos armazena a quantidade de linhas presente na matriz Matriz_Janelada_Dados_Ruidos.
    numero_linhas_Matriz_Janelada_Dados_Ruidos = len(Matriz_Janelada_Dados_Ruidos)
    
    # Definição do índice da metade da matriz. 
    # Obs.: nesse caso está configurado para metade dos dados serem de treino e teste.
    indice_metade = numero_linhas_Matriz_Janelada_Dados_Ruidos // 2
        
    # A primeira metade corresponde a matriz Matriz_Janelada_Dados_Ruidos_Treino.
    Matriz_Janelada_Dados_Ruidos_Treino = Matriz_Janelada_Dados_Ruidos[ : indice_metade]
        
    # A segunda metade corresponde a matriz Matriz_Janelada_Dados_Ruidos_Teste.
    Matriz_Janelada_Dados_Ruidos_Teste = Matriz_Janelada_Dados_Ruidos[indice_metade : ]
          
    # A função retorna as matrizes janeladas de dados separadas na etapas de treino e teste, respectivamente.    
    return Matriz_Janelada_Dados_Ruidos_Treino, Matriz_Janelada_Dados_Ruidos_Teste
        
### --------------------------------------------------------------------------------------------------------------------------- ###

### -------------------------------- 4) FUNÇÃO PARA A CONSTRUÇÃO DA MATRIZ DE COVARIÂNCIA ------------------------------------- ###

# Definição da função para o cálculo da matriz de covariância a partir dos dados de ruídos.
def funcao_matriz_covariancia(Matriz_Janelada_Dados_Ruidos):
    
    # Obs.: a correção de Bessel não é aplicada.
    
    # Cálculo da matriz de covariância considerando que as variáveis estão dispostas nas colunas da matriz de dados de ruídos.
    Matriz_Covariancia_Ruidos = np.cov(Matriz_Janelada_Dados_Ruidos, rowvar = False, ddof = 0)
    
    # A função retorna a matriz de covariância de ruídos.
    return Matriz_Covariancia_Ruidos

### --------------------------------------------------------------------------------------------------------------------------- ###

### ----------------------------- 5) FUNÇÃO PARA A CONSTRUÇÃO DA MATRIZ DE COVARIÂNCIA COMO IDENTIDADE ------------------------ ###

# Definição da função para a matriz de covariância ser igual a identidade.
def funcao_matriz_covariancia_identidade(numero_janelamento):
    
    # A matriz de covariância é igual a identidade.
    Matriz_Covariancia_Identidade = np.eye(numero_janelamento)
    
    # A função retorna a matriz de covariância igual a identidade.
    return Matriz_Covariancia_Identidade

### --------------------------------------------------------------------------------------------------------------------------- ###

### ---------------------------- 6) FUNÇÃO PARA O CÁLCULO DA MÉDIA DAS AMOSTRAS DE RUÍDOS ------------------------------------- ###

# Definição da função para o cálculo da média das amostras de ruidos da etapa de treino.
def funcao_media_amostras_ruidos(n_janelamento, Matriz_Janelada_Ruidos_Treino):
    
    # A variavél vetor_medias_amostras_ruidos inicialmente é definida como zero.
    vetor_medias_amostras_ruidos = np.zeros(n_janelamento)
    
    # Para o índice indice_variavel_ruido de zero até a quantidade de janelamento.
    for indice_variavel_ruido in range(n_janelamento):
        
        # A variável vetor_amostras_ruidos rececebe a coluna de índice indice_variavel_ruido da matriz Matriz_Janelada_Ruidos_Treino.
        vetor_amostras_ruidos = Matriz_Janelada_Ruidos_Treino[:, indice_variavel_ruido]
        
        # Cálculo da média das amostras de ruído.
        valor_media_amostras_ruidos = np.mean(vetor_amostras_ruidos)
        
        # O elemento de índice indice_variavel_ruido do vetor vetor_medias_amostras_ruidos recebe valor_media_amostras_ruidos.
        vetor_medias_amostras_ruidos[indice_variavel_ruido] = valor_media_amostras_ruidos
      
    # A função retorna o vetor_medias_amostras_ruidos.  
    return vetor_medias_amostras_ruidos

### --------------------------------------------------------------------------------------------------------------------------- ###