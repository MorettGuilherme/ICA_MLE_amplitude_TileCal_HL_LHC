# Universidade do Estado do Rio de Janeiro - UERJ.
# Instituto Politécnico - IPRJ.
# Programa de Pós-graduação em Modelagem Computacional - PPGMC - Doutorado.
# EXPERIMENTO ATLAS - Reconstrução de sinal pelo método baseado no Estimador de Máxima Verossimilhança (Maximum Likelihood Estimator - MLE) com pré-processamento por Análise de Componentes Independentes (Independent Component Analysis - ICA).
# Autor: Guilherme Barroso Morett.
# Data: 22 de novembro de 2025.

# Objetivo do código: plote do histograma da função de densidade de probabilidade (Probability Density Function - PDF) marginal ou conjunta de uma variável aleatória.

"""

Organização do Código:

Instruções presentes:

1) Instrução para o plote do histograma da função de densidade de probabilidade (PDF) marginal de uma variável aleatória.
Entrada: número de janelamento, número de ocupação, vetor com os valores centrais de cada bin, vetor com as probabilidades de cada bin.
Saída: nada.

2) Instrução para o plote do histograma tridimensional da função de densidade de probabilidade (PDF) conjunta de duas variáveis aleatórias.
Entrada: número de janelamento, número de ocupação, matriz com os valores centrais de cada bin da primeira variável aleatória, matriz com os valores de cada bin para a segunda variável aleatória, matriz com os valores da probabilidade conjunta.
Saída: nada.

3) Instrução para o plote do mapa de calor da função de densidade de probabilidade (PDF) conjunta de duas variáveis aleatórias.
Entrada: número de janelamento, número de ocupação, matriz com os valores centrais de cada bin da primeira variável aleatória, matriz com os valores centrais de cada bin para a segunda variável aleatória, matriz com os valores da probabilidade conjunta.
Saída: nada.

4) Instrução principal.
Entrada: nada.
Saída: nada.

"""

# Importação das bibliotecas.
import numpy as np
import matplotlib.pyplot as plt
import random as rd
import os
from termcolor import colored
from mpl_toolkits.mplot3d import Axes3D

# Importação dos arquivos.
from leitura_dados_ruidos_ICA_MLE import *
from PDF_variavel_aleatoria_ICA_MLE import *

# Impressão de uma linha que representa o início do programa.
print("\n----------------------------------------------------------------------------------------------------------------------\n")

# Título do programa.

# A variável titulo_programa armazena o título em negrito.
titulo_programa = colored("Análise da distribuição de probabilidades estimada de uma variável aleatória:\n", attrs=["bold"])

# Impressão do título do programa.
print(titulo_programa)

### ------------------------------- 1) INSTRUÇÃO PARA O PLOTE DO HISTOGRAMA DA PDF MARGINAL ----------------------------------- ###

# Definição da instrução para o plote do histograma da função de densidade de probabilidade (PDF) marginal.
def instrucao_histograma_PDF_marginal(numero_ocupacao, numero_janelamento, numero_X, vetor_centro_bins_histograma, vetor_X_PDF_histograma):
    
    # A variável valor_lagura_bin armazena a largura de cada bin.
    valor_largura_bin = vetor_centro_bins_histograma[1] - vetor_centro_bins_histograma[0]
    
    # Cálculo da área unitária de cada bin.
    vetor_area_bin = vetor_X_PDF_histograma * valor_largura_bin
    
    # Cálculo da valor total da área aproximada do histograma da PDF.
    valor_area_total_PDF = np.sum(vetor_area_bin)
    
    # Impressão de mensagem no terminal.
    print(f"Área total da PDF: {valor_area_total_PDF}")
    
    # Nomeação do eixo x.
    plt.xlabel('x (ADC Count)', fontsize = 18)
        
    # Definição do tamanho dos números do eixo x.    
    plt.xticks(fontsize = 16)

    # Nomeação do eixo y.
    plt.ylabel('Densidade de probabilidade', fontsize = 18)
    
    # Definição do tamanho dos números do eixo y.
    plt.yticks(fontsize = 16)
    
    #plt.title(f'PDF normalizada estimada - Variável aleatória {numero_X}, Ocupação: {numero_ocupacao}, Janelamento: {numero_janelamento}')
    
    # Comando para o plote do gráfico em barras da PDF normalizada da variável aleatória.
    plt.bar(vetor_centro_bins_histograma, vetor_X_PDF_histograma, width = valor_largura_bin, align = 'center', edgecolor = 'black', alpha = 0.7)
    
    # Criação de grid.
    plt.grid()

    # Exibição do gráfico.
    plt.show()
    
### --------------------------------------------------------------------------------------------------------------------------- ###

### ---------------------------- 2) INSTRUÇÃO PARA O PLOTE DO HISTOGRAMA 3D da PDF CONJUNTA ----------------------------------- ###

def instrucao_histograma_PDF_conjunta(numero_ocupacao, numero_janelamento, numero_X1, numero_X2, Matriz_Posicao_Centro_Bins_X1, Matriz_Posicao_Centro_Bins_X2, Matriz_PDF_Conjunta):
    
    # Criação de  uma figura com tamanho 7×6 polegadas.
    fig = plt.figure(figsize = (7, 6))
    
    # Adiciona um eixo 3D à figura (usando a projeção '3d').
    ax = fig.add_subplot(111, projection = '3d')

    # Cálculo da largura do bin na direção x.
    valor_dx = np.abs(np.mean(np.diff(np.unique(Matriz_Posicao_Centro_Bins_X1))))
    
    # Cálculo da largura do bin na direção y.
    valor_dy = np.abs(np.mean(np.diff(np.unique(Matriz_Posicao_Centro_Bins_X2))))
    
    valor_volume_total_PDF_conjunta = np.sum(Matriz_PDF_Conjunta) * valor_dx * valor_dy

    # Impressão no terminal
    print(f"Volume total da PDF conjunta = {valor_volume_total_PDF_conjunta:.6f}")

    # Transforma as matrizes em vetores (achatamento).
    x = Matriz_Posicao_Centro_Bins_X1.ravel()
    y = Matriz_Posicao_Centro_Bins_X2.ravel()
    dz = Matriz_PDF_Conjunta.ravel()

    # Criação de vetores para largura das barras.
    valor_largura_dx = np.full_like(dz, valor_dx)
    valor_largura_dy = np.full_like(dz, valor_dy)

    # Plot 3D em barras
    ax.bar3d(x, y, np.zeros_like(dz), valor_largura_dx, valor_largura_dy, dz, shade = True, color = 'mediumblue', alpha = 0.8)

    # Rótulos e título.
    ax.set_xlabel(f'$X_{{{numero_X1}}}$', fontsize = 18)
    ax.set_ylabel(f'$X_{{{numero_X2}}}$', fontsize = 18)
    ax.set_zlabel(r'$f_{X,Y}(x, y)$', fontsize = 18)
    ax.set_title(f'Probabilidade conjunta - Variáveis aleatórias {numero_X1} e {numero_X2}\nOcupação: {numero_ocupacao}, Janelamento: {numero_janelamento}')

    # Exibição do gráfico.
    plt.show()
### --------------------------------------------------------------------------------------------------------------------------- ###

def instrucao_mapa_calor_PDF_conjunta(numero_ocupacao, numero_janelamento, numero_X1, numero_X2, Matriz_Posicao_Centro_Bins_X1, Matriz_Posicao_Centro_Bins_X2, Matriz_PDF_Conjunta):

    # Criação de  uma figura com tamanho 8×6 polegadas.
    plt.figure(figsize = (8,6))
    
    # Cálculo da largura do bin na direção x.
    valor_dx = np.abs(np.mean(np.diff(np.unique(Matriz_Posicao_Centro_Bins_X1))))
    
    # Cálculo da largura do bin na direção y.
    valor_dy = np.abs(np.mean(np.diff(np.unique(Matriz_Posicao_Centro_Bins_X2))))
    
    valor_volume_total_PDF_conjunta = np.sum(Matriz_PDF_Conjunta) * valor_dx * valor_dy

    # Impressão no terminal
    print(f"Volume total da PDF conjunta = {valor_volume_total_PDF_conjunta:.6f}")

    # Plot do mapa de calor (heatmap).
    plt.pcolormesh(Matriz_Posicao_Centro_Bins_X1, Matriz_Posicao_Centro_Bins_X2, Matriz_PDF_Conjunta, shading = 'auto', cmap = 'viridis')

    # Barra de cores (escala de probabilidade).
    cbar = plt.colorbar()
    cbar.set_label(r'$f_{X,Y}(x, y)$', fontsize=14)

    # Rótulos e título.
    plt.xlabel(f'$X_{{{numero_X1}}}$', fontsize = 18)
    plt.ylabel(f'$X_{{{numero_X2}}}$', fontsize = 18)
    plt.title(f'Mapa de Calor - PDF Conjunta\nVariáveis {numero_X1} e {numero_X2}\nOcupação: {numero_ocupacao}, Janelamento: {numero_janelamento}', fontsize = 14)

    plt.tight_layout()
    plt.show()

### ----------------------------------------- 4) INSTRUÇÃO PRINCIPAL ---------------------------------------------------------- ###

# Definição da instrução principal para o plot do histograma da função de densidade de probabilidade da variável aleatória.
def instrucao_principal_histograma_variavel_aleatoria():
    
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
    print("Opcões de análise da função de densidade de probabilidade (PDF):\nMarginal - A\nConjunta - B")
    
    # A variável tipo_PDF recebe a opção digitada no terminal para a PDF analisada.
    tipo_PDF = str(input("Digite a opção desejada: "))
    
    # Caso a variável tipo_PDF seja igual a "A".
    if tipo_PDF == "A":
        
        # A variável n_X armazena o tipo da variável aleatória desejada.
        n_X = int(input("Digite a variável aleatória desejada: "))
    
        # A variável valores_X é uma lista com os valores aceitáveis para designar a variável aleatória.
        valores_X= list(range(1,n_janelamento + 1,1))

        # Caso o valor digitado armazenado na variável n_X não estiver presente na lista valores_X.
        if n_X not in valores_X:
    
            # Exibição de uma mensagem de alerta de que a variável aleatória é inválida.
            print("A variável aleatória desejada é inválida.")
            print("--------------------------------------------------------------------------------------------------------------")
            # A execução do programa é interrompida.
            exit(1)
        
        # Chamada ordenada de funções.
    
        dados_ruidos = funcao_leitura_dados_ruidos(n_ocupacao)
        Dados_Ruidos_Janelados = funcao_matriz_amostras_ruidos_janelamento(n_janelamento, dados_ruidos)
        indice_X = n_X-1
        X = Dados_Ruidos_Janelados[:, indice_X]
        centro_bins_histograma, X_PDF_histograma = funcao_valores_discretos_PDF_marginal(X)
        x = 250
        interpolacao_X_PDF_marginal = funcao_interpolacao_variavel_aleatoria_PDF_marginal(centro_bins_histograma, X_PDF_histograma)
        PDF_x = interpolacao_X_PDF_marginal(x)
        print(f"O valor da PDF marginal em x = {x} é {PDF_x}")
        instrucao_histograma_PDF_marginal(n_ocupacao, n_janelamento, n_X, centro_bins_histograma, X_PDF_histograma)
    
    # Caso a variável tipo_PDF seja igual a "B".
    elif tipo_PDF == "B":
        
        # A variável n_X1 armazena o tipo da primeira variável aleatória.
        n_X1 = int(input("Digite a primeira variável aleatória desejada: "))
        
        # A variável n_X2 armazena o tipo da segunda variável aleatória.
        n_X2 = int(input("Digite a segunda variável aleatória desejada: "))
    
        # A variável valores_X é uma lista com os valores aceitáveis para designar a variável aleatória.
        valores_X = list(range(1, n_janelamento + 1,1))

        # Caso o valor digitado armazenado na variável n_X1 não estiver presente na lista valores_X.
        if n_X1  not in valores_X:
    
            # Exibição de uma mensagem de alerta de que a variável aleatória é inválida.
            print("A primeira variável aleatória desejada é inválida.")
            print("-------------------------------------------------------------------------------------------------")
            # A execução do programa é interrompida.
            exit(1)
            
         # Caso o valor digitado armazenado na variável n_X2 não estiver presente na lista valores_X.
        if n_X2  not in valores_X:
    
            # Exibição de uma mensagem de alerta de que a variável aleatória é inválida.
            print("A segunda variável aleatória desejada é inválida.")
            print("-------------------------------------------------------------------------------------------------")
            # A execução do programa é interrompida.
            exit(1)
        
        # Chamada ordenada de funções.
    
        dados_ruidos = funcao_leitura_dados_ruidos(n_ocupacao)
        Dados_Ruidos_Janelados = funcao_matriz_amostras_ruidos_janelamento(n_janelamento, dados_ruidos)
        indice_X1 = n_X1 - 1
        indice_X2 = n_X2 - 1
        X1 = Dados_Ruidos_Janelados[:, indice_X1]
        X2 = Dados_Ruidos_Janelados[:, indice_X2]
        Posicao_Centro_Bins_X1, Posicao_Centro_Bins_X2 , PDF_Conjunta_Normalizada, posicao_centro_bins_x1, posicao_centro_bins_x2 = funcao_valores_discretos_PDF_conjunta(X1, X2)
        interpolacao_X_PDF_Conjunta = funcao_interpolacao_variavel_aleatoria_PDF_conjunta(posicao_centro_bins_x1, posicao_centro_bins_x2, PDF_Conjunta_Normalizada)
        print(PDF_Conjunta_Normalizada.shape)
        x1 = 137
        x2 = 251
        valor_PDF_conjunta = interpolacao_X_PDF_Conjunta(x1, x2)[0][0]
        print(f"O valor da PDF em x = ({x1},{x2}) é {valor_PDF_conjunta}")
        
        # Impressão de mensagem no terminal.
        print("Opções de gráficos da função de densidade de probabilidade (PDF) conjunta:\nHistograma - C\nMapa de calor - D")
        
        # A variável tipo_PDF_conjunta armazena o valor digitado no terminal pelo usuário.
        tipo_PDF_conjunta = str(input("Digite a opção de gráfico da PDF conjunta desejada: "))
        
        # Caso a variável tipo_PDF_conjunta seja igual a "C".
        if tipo_PDF_conjunta == "C":
            
            instrucao_histograma_PDF_conjunta(n_ocupacao, n_janelamento, n_X1, n_X2, Posicao_Centro_Bins_X1, Posicao_Centro_Bins_X2, PDF_Conjunta_Normalizada)
        
        # Caso a variável tipo_PDF_conjunta seja igual a "D".
        elif tipo_PDF_conjunta == "D":
            
            instrucao_mapa_calor_PDF_conjunta(n_ocupacao, n_janelamento, n_X1, n_X2, Posicao_Centro_Bins_X1, Posicao_Centro_Bins_X2, PDF_Conjunta_Normalizada)
        
        else:
            
            # Exibição de uma mensagem de alerta de que a opção de gráfico da PDF é inválida.
            print("A opção de gráfico da função de probabilidade conjunta (PDF) conjunta é inválida.")
            print("-------------------------------------------------------------------------------------------------")
            # A execução do programa é interrompida.
            exit(1)
            
    else:
        
        # Exibição de uma mensagem de alerta de que a PDF é inválida.
        print("A opção da função de probabilidade (PDF) é inválida.")
        print("-------------------------------------------------------------------------------------------------")
        # A execução do programa é interrompida.
        exit(1)
        
### --------------------------------------------------------------------------------------------------------------------------- ###
  
# Chamada da instrução principal do código.
instrucao_principal_histograma_variavel_aleatoria()

### --------------------------------------------------------------------------------------------------------------------------- ###

# Impressão de uma linha que representa o fim do programa.
print("\n----------------------------------------------------------------------------------------------------------------------\n")