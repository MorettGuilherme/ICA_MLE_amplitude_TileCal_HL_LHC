# Universidade do Estado do Rio de Janeiro - UERJ.
# Instituto Politécnico - IPRJ.
# Programa de Pós-graduação em Modelagem Computacional - PPGMC - Doutorado.
# EXPERIMENTO ATLAS - Reconstrução de sinal pelo método baseado no Estimador de Máxima Verossimilhança (Maximum Likelihood Estimator - MLE) com pré-processamento por Análise de Componentes Independentes (Independent Component Analysis - ICA).
# Autor: Guilherme Barroso Morett.
# Data: 22 de novembro de 2025.

# Objetivo do código: aplicação da técnica de validação cruzada K-Fold no método MLE com pré-processamento ICA.

""" 

Organização do código:

Funções presentes:

1) Instrução para salvar em arquivos os dados estatísticos pela validação cruzada k-Fold para a análise do erro de estimação da amplitude pelo método MLE com pré-processamento ICA.
Entrada: número de ocupação, número de janelamento, média do dado estatístico, variância do dado estatístico e desvio padrão do dado estatístico do erro de estimação da amplitude.
Saída: nada.

2) Instrução da validação cruzada K-Fold para a análise do erro de estimação da amplitude pelo método MLE com pré-processamento ICA.
Entrada: número de ocupação, número de janelamento, matriz janelada de sinais, matriz janelada de ruídos e vetor janelado da amplitude de referência. 
Saída: nada.

3) Instrução principal do código.
Entrada: nada.
Saída: nada.

"""

# Importação de bibliotecas.
import numpy as np
import os
from tqdm import tqdm
import time
from termcolor import colored

# Importação dos arquivos.
from metodo_ICA_MLE import *
from funcao_pulso_referencia_e_derivada_ICA_MLE import *
from leitura_dados_OC_ICA_MLE import *
from leitura_dados_ruidos_ICA_MLE import *
from calculo_erro_estimacao_ICA_MLE import *
from calculo_MI_ICA import *

# Impressão de uma linha que representa o início do programa.
print("\n----------------------------------------------------------------------------------------------------------------------\n")

# Título do programa.

# A variável titulo_programa armazena o título em negrito.
titulo_programa = colored("Geração de arquivos de saída pela técnica de validação cruzada K-Fold para a análise do erro de estimação da amplitude pelo método MLE com pré-processamento ICA:\n", attrs = ["bold"])

# Impressão do título do programa.
print(titulo_programa)

### ------------ 1) INSTRUÇÃO PARA SALVAR OS DADOS ESTATÍSTICOS DO K-FOLD PELO MÉTODO MLE COM PRÉ-PROCESSAMENTO ICA ----------- ###

# Definição da instrução para salvar as médias dos dados estatísticos da validação cruzada K-Fold em arquivo de saída para a análise do erro de estimação da amplitude pelo método MLE com pré-processamento ICA.
def instrucao_arquivo_saida_dados_estatisticos_k_fold_erro_estimacao_ICA_MLE(numero_ocupacao, numero_janelamento, dado, media_dado_erro_estimacao_amplitude, variancia_dado_erro_estimacao_amplitude, desvio_padrao_dado_erro_estimacao_amplitude):

    # A variavel dado_titulo recebe a string dado com a primeira letra sendo maiúscula.
    dado_titulo = dado.capitalize()

    # Definição da pasta que contém o arquivo de saída.
    pasta_saida = f"K_Fold_Amplitude_{dado_titulo}_Dados_Estatisticos_ICA_MLE"

    # Definição do título presente no arquivo de saída.
    titulo_arquivo_saida = f"janelamento,media_{dado}_erro,var_{dado}_erro,DP_{dado}_erro\n"

    # Caso a pasta não exista.
    if not os.path.exists(pasta_saida):
        
        # Criação da pasta de saída.
        os.makedirs(pasta_saida)

    # Nome do arquivo de saida.
    arquivo_saida = f"k_fold_amplitude_{dado}_dados_estatisticos_ICA_MLE_OC_{numero_ocupacao}.txt"

    # Caminho completo para o arquivo de saída.
    caminho_arquivo_saida = os.path.join(pasta_saida, arquivo_saida)

    # Comando para tentar realizar uma operação.
    try:
        
        # Abre o arquivo presente no endereço caminho_arquivo_saida como a variável arquivo_saida_dados_estatisticos_k_fold no modo leitura.
        with open(caminho_arquivo_saida, 'r') as arquivo_saida_dados_estatisticos_k_fold:
            
            # A variável primeiro_caractere recebe o primeiro elemento presente no arquivo_saida_dados_estatisticos_k_fold.
            primeiro_caractere = arquivo_saida_dados_estatisticos_k_fold.read(1)
            
            # Caso não haja nada na variável primeiro_caractere.
            if not primeiro_caractere:
                
                # Abre o arquivo presente no endereço caminho_arquivo_saida como file no modo acrescentar.
                with open(caminho_arquivo_saida, 'a') as file:
                    
                    # Escreve o título no arquivo file.
                    file.write(titulo_arquivo_saida)
                    
    # Excessão de erro ao encontrar o arquivo no caminho fornecido.                
    except FileNotFoundError:
        
        # Abre o arquivo presente no endereço caminho_arquivo_saida como file no modo escrita.
        with open(caminho_arquivo_saida, 'w') as file:
            
            # Escreve o título no arquivo file.
            file.write(titulo_arquivo_saida)

    # Comando para tentar realizar uma operação.
    try:
        
        # Abre o arquivo presente no endereço caminho_arquivo_saida como arquivo_saida_dados_estatisticos no modo acrescentar.
        with open(caminho_arquivo_saida, "a") as arquivo_saida_dados_estatisticos:
            
            # Escrita dos dados de interesse no arquivo_saida_dados_estatisticos.
            arquivo_saida_dados_estatisticos.write(f"{numero_janelamento},{media_dado_erro_estimacao_amplitude},{variancia_dado_erro_estimacao_amplitude},{desvio_padrao_dado_erro_estimacao_amplitude}\n")
   
    # Excessão.
    except Exception as e:
        
        # Impressão de mensagem de alerta.
        print("Ocorreu um erro ao atualizar o arquivo de saída dos dados estatísticos:", str(e))

### --------------------------------------------------------------------------------------------------------------------------- ###

### --- 2) INSTRUÇÃO PARA A VALIDAÇÃO CRUZADA K-FOLD PARA A ESTIMAÇÃO DA AMPLITUDE PELO MÉTODO MLE COM PRÉ-PROCESSAMENTO ICA -- ###

# Definição da instrução da técnica de validação cruzada K-Fold para a análise do erro de estimação da amplitude pelo método MLE com pré-processamento ICA.
def instrucao_K_fold_MLE_gaussiano(numero_ocupacao, numero_janelamento, Matriz_Janelada_Sinais, Matriz_Janelada_Ruidos, vetor_janelado_amplitude_referencia):
    
    # Criação da lista vazia blocos_sinais.
    blocos_sinais = []
    
    # Criação da lista vazia blocos_ruidos.
    blocos_ruidos = []

    # Criação da lista vazia blocos_amplitude_referencia.
    blocos_amplitude_referencia = []

    # Criação da variável quantidade_blocos que armazena a quantidade de blocos.
    quantidade_blocos = 100
    
    # A variável numero_linhas_Matriz_Janelada_Sinais recebe a quantidade de linhas presente na matriz Matriz_Janelada_Sinais.
    numero_linhas_Matriz_Janelada_Sinais = len(Matriz_Janelada_Sinais)

    # Definição da quantidade de elementos de cada bloco.
    quantidade_elementos_bloco = numero_linhas_Matriz_Janelada_Sinais // quantidade_blocos
    
    # Obtenção da função pulso de referência de acordo com o janelamento.
    pulso_referencia = funcao_pulso_referencia(numero_janelamento)
    
    # Para i de início em zero até a quantidade de elementos de amostras com incremento igual a quantidade_elementos_bloco.
    for i in range(0, numero_linhas_Matriz_Janelada_Sinais, quantidade_elementos_bloco):
    
        # Definição do bloco de sinais.
        bloco_sinais = Matriz_Janelada_Sinais[i : i+quantidade_elementos_bloco]
        # O bloco de sinais é acrescentado a lista dos blocos de sinais.
        blocos_sinais.append(bloco_sinais)
        
        # Definição do bloco de ruídos.
        bloco_ruidos = Matriz_Janelada_Ruidos[i : i+quantidade_elementos_bloco]
        # O bloco de ruídos é acrescentado a lista dos blocos de ruídos.
        blocos_ruidos.append(bloco_ruidos)
    
        # Definição do bloco dos dados da amplitude de referência.
        bloco_amplitude_referencia = vetor_janelado_amplitude_referencia[i : i+quantidade_elementos_bloco]
        # O bloco da amplitude de referência é acrescentado a lista dos blocos da amplitude de referência.
        blocos_amplitude_referencia.append(bloco_amplitude_referencia)
    
    # Definição da lista vazia lista_bloco_media_erro_estimacao_amplitude.
    lista_blocos_media_erro_estimacao_amplitude = []
    
    # Definição da lista vazia lista_bloco_variancia_erro_estimacao_amplitude.
    lista_blocos_variancia_erro_estimacao_amplitude = []
    
    # Definição da lista vazia lista_bloco_desvio_padrao_erro_estimacao_amplitude.
    lista_blocos_desvio_padrao_erro_estimacao_amplitude = []
     
    # A variável numero_linhas_blocos_sinais recebe a quantidade de elementos presente em cada blocos de sinais.
    numero_linhas_blocos_sinais = len(blocos_sinais)
    
    # Para indice_bloco de zero até o número de linhas dos blocos de sinais.
    for indice_teste in range(0, numero_linhas_blocos_sinais):
        
        # Definição do bloco_teste_sinais como sendo aquele de índice igual ao indice_teste.
        bloco_teste_sinais = blocos_sinais[indice_teste]
        
        # Definição do bloco_treino_sinais como sendo aqueles de índices diferentes do indice_teste.
        bloco_treino_sinais = blocos_sinais[ : indice_teste]+blocos_sinais[indice_teste+1 : ]
        # Reescreve os elementos bloco_treino_sinais em sequência, uma lista unidimensional.
        bloco_treino_sinais = [elemento for sublista in bloco_treino_sinais for elemento in sublista]
        
        # Definição do bloco_teste_ruidos como sendo aquele de índice igual ao indice_teste.
        bloco_teste_ruidos = blocos_ruidos[indice_teste]
        
        # Definição do bloco_treino_ruidos como sendo aqueles de índice diferentes do indice_teste.
        bloco_treino_ruidos = blocos_ruidos[ : indice_teste]+blocos_ruidos[indice_teste+1 : ]
        # Reescreve os elementos blco_treino_ruidos em sequência, uma lista unidimensional.
        bloco_treino_ruidos = [elemento for sublista in bloco_treino_ruidos for elemento in sublista]
        
        # Definição do bloco_teste_amplitude_referencia como sendo aquele de índice igual ao indice_teste.
        bloco_teste_amplitude_referencia = blocos_amplitude_referencia[indice_teste]
        
        # Definição do bloco_treino_amplitude_referencia como sendo aqueles de índices diferentes do indice_teste.
        bloco_treino_amplitude_referencia = blocos_amplitude_referencia[:indice_teste]+blocos_amplitude_referencia[indice_teste+1 : ]
        # Reescreve os elementos bloco_treino_amplitude_referencia em sequência, uma lista unidimensional.
        bloco_treino_amplitude_referencia = [elemento for sublista in bloco_treino_amplitude_referencia for elemento in sublista]
        
        # Cálculo da matriz de covariância dos ruídos.
        Bloco_Treino_Covariancia_Ruidos = funcao_matriz_covariancia(bloco_treino_ruidos)
        
        Bloco_S, _, Bloco_W = funcao_Fast_ICA(numero_janelamento, bloco_treino_ruidos)
        
        bloco_dados_interpolador_PDF_marginal = funcao_PDF_marginal_variaveis_aleatorias(Bloco_S)
        
        bloco_treino_sinais = np.array(bloco_treino_sinais)
        bloco_teste_sinais = np.array(bloco_teste_sinais)
        
        # Cálculo do erro de estimação da amplitude pelo método MLE com pré-processamento ICA.
        bloco_amplitude_estimada_ICA_MLE = funcao_aplicacao_ICA_MLE(bloco_treino_sinais, bloco_teste_sinais, Bloco_Treino_Covariancia_Ruidos, Bloco_W, pulso_referencia, bloco_dados_interpolador_PDF_marginal)
        
        bloco_erro_estimacao_amplitude_ICA_MLE = funcao_erro_estimacao_amplitude(bloco_teste_amplitude_referencia, bloco_amplitude_estimada_ICA_MLE)
        
        # Cálculo dos dados estatísticos de cada bloco.
        bloco_media_erro_estimacao_amplitude_ICA_MLE, bloco_variancia_erro_estimacao_amplitude_ICA_MLE, bloco_desvio_padrao_erro_estimacao_amplitude_ICA_MLE = funcao_dados_estatisticos_erro_estimacao_amplitude(bloco_erro_estimacao_amplitude_ICA_MLE)
        
        # Adiciona essas informações em suas respectivas listas.    
        lista_blocos_media_erro_estimacao_amplitude.append(bloco_media_erro_estimacao_amplitude_ICA_MLE)
        lista_blocos_variancia_erro_estimacao_amplitude.append(bloco_variancia_erro_estimacao_amplitude_ICA_MLE)
        lista_blocos_desvio_padrao_erro_estimacao_amplitude.append(bloco_desvio_padrao_erro_estimacao_amplitude_ICA_MLE)
        
    # Cálculo dos dados estatísticos da média.
    media_media_blocos_erro_estimacao_amplitude = np.mean(lista_blocos_media_erro_estimacao_amplitude)
    variancia_media_blocos_erro_estimacao_amplitude = np.var(lista_blocos_variancia_erro_estimacao_amplitude)
    desvio_padrao_media_blocos_erro_estimacao_amplitude = np.std(lista_blocos_desvio_padrao_erro_estimacao_amplitude)
     
    # A variável dado_media recebe a string "media".
    dado_media = "media" 
    
    # Salva a informação dos dados estatísticos da média do erro de estimação da amplitude em seus respectivos arquivos de saída.   
    instrucao_arquivo_saida_dados_estatisticos_k_fold_erro_estimacao_ICA_MLE(numero_ocupacao, numero_janelamento, dado_media , media_media_blocos_erro_estimacao_amplitude, variancia_media_blocos_erro_estimacao_amplitude, desvio_padrao_media_blocos_erro_estimacao_amplitude) 
     
    # Cálculo dos dados estatísticos da variância.
    media_variancia_blocos_erro_estimacao_amplitude = np.mean(lista_blocos_variancia_erro_estimacao_amplitude)
    variancia_variancia_blocos_erro_estimacao_amplitude = np.var(lista_blocos_variancia_erro_estimacao_amplitude)
    desvio_padrao_variancia_blocos_erro_estimacao_amplitude = np.std(lista_blocos_variancia_erro_estimacao_amplitude)
      
    # A variável dado_variancia recebe a string "variancia".
    dado_variancia = "variancia"
      
    # Salva a informação dos dados estatísticos da variância do erro de estimação da amplitude em seus respectivos arquivos de saída.  
    instrucao_arquivo_saida_dados_estatisticos_k_fold_erro_estimacao_ICA_MLE(numero_ocupacao, numero_janelamento, dado_variancia, media_variancia_blocos_erro_estimacao_amplitude, variancia_variancia_blocos_erro_estimacao_amplitude, desvio_padrao_variancia_blocos_erro_estimacao_amplitude) 
        
    # Cálculo dos dados estatísticos do desvio padrão.
    media_desvio_padrao_blocos_erro_estimacao_amplitude = np.mean(lista_blocos_desvio_padrao_erro_estimacao_amplitude)
    variancia_desvio_padrao_blocos_erro_estimacao_amplitude = np.var(lista_blocos_desvio_padrao_erro_estimacao_amplitude)
    desvio_padrao_desvio_padrao_blocos_erro_estimacao_amplitude = np.std(lista_blocos_desvio_padrao_erro_estimacao_amplitude)
    
    # A variável dado_desvio_padrao recebe a string "desvio_padrao".
    dado_desvio_padrao = "desvio_padrao"
    
    # Salva a informação dos dados estatísticos do desvio padrão do erro de estimação da amplitude em seus respectivos arquivos de saída.
    instrucao_arquivo_saida_dados_estatisticos_k_fold_erro_estimacao_ICA_MLE(numero_ocupacao, numero_janelamento, dado_desvio_padrao, media_desvio_padrao_blocos_erro_estimacao_amplitude, variancia_desvio_padrao_blocos_erro_estimacao_amplitude, desvio_padrao_desvio_padrao_blocos_erro_estimacao_amplitude) 
    
### --------------------------------------------------------------------------------------------------------------------------- ### 

### ---------------------------------------- 3) INSTRUÇÃO PRINCIPAL DO CÓDIGO ------------------------------------------------- ###
  
# Definição da instrução principal do código.
def instrucao_principal_K_fold_ICA_MLE():
    
    # A variável ocupacao_inicial armazena o valor inicial da ocupação que é 10.
    ocupacao_inicial = 10
    
    # A variável ocupacao_final armazena o valor final da ocupação que é 100.
    ocupacao_final = 100
    
    # A variável incremento_ocupacao armazena o valor de incremento entre as ocupações.
    incremento_ocupacao = 10
    
    # A variável n_janelamento_inicial armazena o valor inicial do janelamento que é 7.
    n_janelamento_inicial = 7
    
    # A variável n_janelamento_final armazena o valor final do janelamento que é 19.
    n_janelamento_final = 19
    
    # A variável incremento_janelamento armazena o valor do incremento entre os janelamentos.
    incremento_janelamento = 2
    
    # Para o número de ocupações de 0 até 100 com incremento de 10. 
    for n_ocupacao in tqdm(range(ocupacao_inicial, ocupacao_final+1, incremento_ocupacao)):
    
        # Para o número de janelamento de 7 até 19 com incremento de 2.
        for n_janelamento in tqdm(range(n_janelamento_inicial, n_janelamento_final+1, incremento_janelamento)):
    
            # Chamada ordenada das funções.
    
            Dados_OC = funcao_leitura_dados_ocupacao(n_ocupacao)
            
            Dados_OC_Sem_Pedestal = funcao_retirada_pedestal(Dados_OC)
            
            amostras_sinais, amplitude_referencia, fase_referencia = funcao_vetor_sinais_e_parametro_referencia(Dados_OC_Sem_Pedestal)
            
            quantidade_amostras_sinais = len(amostras_sinais)
            
            Sinais_Janelados = funcao_matriz_amostras_sinais_janelamento(n_janelamento, quantidade_amostras_sinais, amostras_sinais)
        
            amplitudes_referencia_janeladas = funcao_vetor_parametro_referencia_janelado(n_janelamento, quantidade_amostras_sinais, amplitude_referencia)
    
            dados_ruidos = funcao_leitura_dados_ruidos(n_ocupacao)
            
            Dados_Ruidos_Janelados = funcao_matriz_amostras_ruidos_janelamento(n_janelamento, dados_ruidos)
    
            instrucao_K_fold_MLE_gaussiano(n_ocupacao, n_janelamento, Sinais_Janelados, Dados_Ruidos_Janelados, amplitudes_referencia_janeladas)
    
### --------------------------------------------------------------------------------------------------------------------------- ###

# Chamada da instrução instrucao_principal_K_fold_ICA_MLE.
instrucao_principal_K_fold_ICA_MLE()
       
### --------------------------------------------------------------------------------------------------------------------------- ###

# Impressão de uma linha que representa o fim do programa.
print("\n----------------------------------------------------------------------------------------------------------------------\n")