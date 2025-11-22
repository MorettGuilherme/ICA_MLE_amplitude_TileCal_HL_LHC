# Universidade do Estado do Rio de Janeiro - UERJ.
# Instituto Politécnico - IPRJ.
# Programa de Pós-graduação em Modelagem Computacional - PPGMC - Doutorado.
# EXPERIMENTO ATLAS - Reconstrução de sinal pelo método baseado no Estimador de Máxima Verossimilhança (Maximum Likelihood Estimator - MLE) com pré-processamento por Análise de Componentes Independentes (Independent Component Analysis - ICA).
# Autor: Guilherme Barroso Morett.
# Data: 22 de novembro de 2025.

"""

Organização do Código:

Instruções presentes:

1) Instrução para o plote do gráfico do mapa de calor da matriz de informação mútua.
Entrada: número de ocupação, número de janelamento e a matriz de informação mútua.
Saída: gráfico do mapa de calor da matriz de informação mútua.

2) Instrução para o plote do gráficos da informação mútua total ao longo das ocupações para dado janelamento antes e após aplicar o ICA.
Entrada: vetor das ocupações, vetor da informação mútua total antes de aplicar o ICA e vetor da informação mútua total após aplicar o ICA.
Saída: nada.

3) Instrução principal.
Entrada: nada.
Saída: nada.

"""

# Importação das bibliotecas.
import numpy as np
import matplotlib.pyplot as plt
from termcolor import colored
from matplotlib import gridspec
from mpl_toolkits.axes_grid1 import make_axes_locatable

# Importação dos arquivos.
from leitura_dados_ruidos_ICA_MLE import *
from calculo_MI_ICA import *

# Impressão de uma linha que representa o início do programa.
print("\n----------------------------------------------------------------------------------------------------------------------\n")

# Título do programa.

# A variável titulo_programa armazena o título em negrito.
titulo_programa = colored("Análise da informação mútua entre variáveis aleatórias:\n", attrs=["bold"])

# Impressão do título do programa.
print(titulo_programa)

### --------------------------- 1) INSTRUÇÃO PARA O PLOTE DO MAPA DE CALOR DA MATRIZ MI ------------------------------------------ ###

# Definição da instrução para o plot do mapa de calor da matriz MI.
def instrucao_mapa_calor_matriz_MI(numero_ocupacao, numero_janelamento, Matriz_MI):
    
    # Criação da figura e eixo principal centralizado.
    fig, ax = plt.subplots(figsize=(6, 5))

    # Exibe o mapa de calor.
    im = ax.imshow(Matriz_MI, cmap='viridis', origin='upper')

    # Criação de um divisor para o eixo principal (permite anexar a barra).
    divider = make_axes_locatable(ax)
    # O comando 'size' controla a espessura da barra; 'pad' o espaçamento entre mapa e barra.
    cax = divider.append_axes("right", size="7%", pad=0.15)

    # Barra de cores.
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label('bits', fontsize=18)
    cbar.ax.tick_params(labelsize=14, width=1.5)  # engrossa os ticks da barra

    # Construção dos eixos.
    n = Matriz_MI.shape[0]
    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(np.arange(1, n + 1), fontsize=14)
    ax.set_yticklabels(np.arange(1, n + 1), fontsize=14)

    # Rótulos e título.
    #ax.set_title(f'Mapa de calor da matriz de informação mútua\nOcupação: {numero_ocupacao} - Janelamento: {numero_janelamento}', fontsize=18)
    ax.set_xlabel('Variável aleatória', fontsize=18)
    ax.set_ylabel('Variável aleatória', fontsize=18)

    # Ajuste final de margens.
    fig.subplots_adjust(left=0.12, right=0.88, top=0.88, bottom=0.12)
    
    # Exibição do mapa de calor.
    plt.show()
    
### ------------------------------------------------------------------------------------------------------------------------------ ###

### ------------------------------ 2) GRÁFICO DA MI TOTAL ANTES E APÓS A APLICAÇÃO DO ICA ---------------------------------------- ###

# Definição da instrução para o plote do gráfico da informação mútua total ao longo da ocupações para dado janelamento antes e após a aplicação da ICA.
def instrucao_grafico_MI_total(numero_janelamento, vetor_ocupacoes, vetor_MI_total_antes_ICA, vetor_MI_total_depois_ICA):
    
    # Criação da figura de tamanho 7x5 polegadas.
    plt.figure(figsize = (7, 5))
    
    # Plote dos gráficos.
    plt.plot(vetor_ocupacoes, vetor_MI_total_antes_ICA, marker = 'o', linestyle = '--', color = 'blue', label = 'Antes ICA', linewidth = 2)
    plt.plot(vetor_ocupacoes, vetor_MI_total_depois_ICA, marker = 'o', linestyle = '--', color = 'red', label = 'Depois ICA', linewidth = 2)
    
    # Rótulos e título
    plt.xlabel('Ocupação percentual', fontsize = 18)
    plt.ylabel('Informação mútua total', fontsize = 18)
    #plt.title(f'Análise da informação mútua total - Janelamento: {numero_janelamento}', fontsize = 18)  
    plt.grid()
    plt.legend(fontsize = 14)
    
    # Exibição do gráfico.
    plt.show()

### ------------------------------------------------------------------------------------------------------------------------------ ###

### ----------------------------------------- 3) INSTRUÇÃO PRINCIPAL ------------------------------------------------------------- ###

# Definição da instrução principal para o plote dos gráficos de informação mútua entre variáveis aleatórias.
def instrucao_principal_grafico_MI():
    
    # A variável n_janelamento armazena a quantidade de janelamento especificada no terminal pelo usuário.
    n_janelamento = int(input("Digite a quantidade de janelamento: "))

    # A variável valores_janelamento é uma lista com os valores aceitáveis do janelamento de 7 até 19 com incremento de dois.
    valores_janelamento = list(range(7,20,2))

    # Caso o valor digitado armazenado na variável n_janelamento não estiver presente na lista valores_janelamento.
    if n_janelamento not in valores_janelamento:
    
        # Exibição de uma mensagem de alerta de que a quantidade de janelamento solicitada é inválida.
        print("Quantidade de janelamento inválida! Opções de janelamento: 7, 9, 11, 13, 15, 17, 19.")
        print("--------------------------------------------------------------------------------------------------------------------")
        # A execução do programa é interrompida.
        exit(1)
    
    # Impressão de mensagem no terminal.
    print("Opcões de análise da informação mútua:\nMapa de calor - A\nGráficos da MI total - B")
    
    # A variável tipo_grafico_MI_ICA recebe a opção digitada no terminal.
    tipo_grafico_MI_ICA = str(input("Digite a opção desejada: "))
    
    # Caso a variável tipo_frafico_MI_ICA seja igual a "A".
    if tipo_grafico_MI_ICA == "A":
        
        # A variável n_ocupacao armazena o valor digitado da ocupação desejada no terminal pelo usuário.
        n_ocupacao = float(input("Digite o valor da ocupação desejada: "))

        # A variável valores_ocupacao é uma lista com os valores aceitáveis de ocupação de 0 até 100.
        valores_ocupacao = list(range(0,101,10))

        # Caso o valor digitado armazenado na variável n_ocupacao não estiver presente na lista valores_ocupacao.
        if n_ocupacao not in valores_ocupacao:
    
            # Exibição de uma mensagem de alerta de que a ocupação solicitada é inválida.
            print("\nNúmero de ocupação inválida!\n")
            # A execução do programa é interrompida.
            exit(1) 

        # O tipo da variável n_ocupacao é convertida para inteiro.
        # Obs.: essa conversão possibilita que a leitura do arquivo possa ser feita corretamente.
        n_ocupacao = int(n_ocupacao)
        
        # Leitura dos dados de ruídos.
        dados_ruidos = funcao_leitura_dados_ruidos(n_ocupacao)
        Dados_Ruidos_Janelados = funcao_matriz_amostras_ruidos_janelamento(n_janelamento, dados_ruidos)
        
        # Impressão de mensagem no terminal.
        print("Opções de mapa de calor:\nAntes ICA - C\nApós ICA - D")
        
        # A variável tipo_mapa_calor_MI_ICA recebe a opção digitada no terminal.
        tipo_mapa_calor_MI_ICA = str(input("Digite a opção desejada: "))
        
        # Caso a variável tipo_mapa_calor_MI_ICA seja igual a "C".
        if tipo_mapa_calor_MI_ICA == "C":   
        
            # Chamada ordenada de funções.
            MI = funcao_matriz_informacao_mutua(n_janelamento, Dados_Ruidos_Janelados)
            instrucao_mapa_calor_matriz_MI(n_ocupacao, n_janelamento, MI)
            
        # Caso a variável tipo_mapa_calor_MI_ICA seja igual a "D".
        elif tipo_mapa_calor_MI_ICA == "D":
            
            # Chamada ordenada de funções.
            
            S, _, _ = funcao_Fast_ICA(n_janelamento, Dados_Ruidos_Janelados)
            MI = funcao_matriz_informacao_mutua(n_janelamento, S)
            instrucao_mapa_calor_matriz_MI(n_ocupacao, n_janelamento, MI)
            
        # Caso contrário:
        else:
            
            # Exibição de uma mensagem de alerta de que o tipo de mapa de calor de informação mútua é inválida.
            print("A opção digitada do mapa de calor para a informação mútua é inválido.")
            print("-------------------------------------------------------------------------------------------------")
            # A execução do programa é interrompida.
            exit(1)
     
    # Caso a variável tipo_MI_ICA seja igual a "B".
    elif tipo_grafico_MI_ICA == "B":
        
        # A variável n_ocupacao_inicial recebe o valor inicial de ocupação.
        n_ocupacao_inicial = 10
        
        # A variável n_ocupacao_final recebe o valor final de ocupação.
        n_ocupacao_final = 100
        
        # A variável n_incremento_ocupacao recebe o valor de incremento entre as ocupações.
        n_incremento_ocupacao = 10
        
        # A variável ocupacoes é um vetor com todas as ocupações.
        ocupacoes = np.array(range(n_ocupacao_inicial, n_ocupacao_final+1, n_incremento_ocupacao))
        
        # Criação da lista lista_informacao_mutua_total_antes_ICA sendo inicialmente vazia.
        lista_informacao_mutua_total_antes_ICA = []
        
        # Criação da lista lista_informacao_mutua_total_depois_ICA sendo inicialmente vazia.
        lista_informacao_mutua_total_depois_ICA = []
        
        # Para numero_ocupacao de zero até o número total de ocupação percentual.
        for n_ocupacao in ocupacoes:
            
            # Leitura dos dados de ruídos.
            dados_ruidos = funcao_leitura_dados_ruidos(n_ocupacao)
            Dados_Ruidos_Janelados = funcao_matriz_amostras_ruidos_janelamento(n_janelamento, dados_ruidos)
            
            # Chamada ordenada de funções para a coleta dos dados da informação mútual total sem ICA.
            MI_antes_ICA = funcao_matriz_informacao_mutua(n_janelamento, Dados_Ruidos_Janelados)
            MI_total_percentual_antes_ICA = funcao_informacao_mutua_total(MI_antes_ICA)
            lista_informacao_mutua_total_antes_ICA.append(MI_total_percentual_antes_ICA)
            
            # Chamada ordenada de funções para a coleta dos dados da informação mútual total com ICA.
            S, _, _ = funcao_Fast_ICA(n_janelamento, Dados_Ruidos_Janelados)
            MI_depois_ICA = funcao_matriz_informacao_mutua(n_janelamento, S)
            MI_total_percentual_depois_ICA = funcao_informacao_mutua_total(MI_depois_ICA)
            lista_informacao_mutua_total_depois_ICA.append(MI_total_percentual_depois_ICA)
        
        # Conversão das listas em numpy array.
        informacao_mutua_total_antes_ICA = np.array(lista_informacao_mutua_total_antes_ICA)
        informacao_mutua_total_depois_ICA = np.array(lista_informacao_mutua_total_depois_ICA)
       
        instrucao_grafico_MI_total(n_janelamento, ocupacoes, informacao_mutua_total_antes_ICA, informacao_mutua_total_depois_ICA) 
            
    else:
        
        # Exibição de uma mensagem de alerta de que o tipo de informação mútua é inválida.
        print("A opção digitada do gráfico da informação mútua é inválida.")
        print("-------------------------------------------------------------------------------------------------")
        # A execução do programa é interrompida.
        exit(1)
        
### --------------------------------------------------------------------------------------------------------------------------- ###
  
# Chamada da instrução principal do código.
instrucao_principal_grafico_MI()

### --------------------------------------------------------------------------------------------------------------------------- ###

# Impressão de uma linha que representa o fim do programa.
print("\n----------------------------------------------------------------------------------------------------------------------\n")