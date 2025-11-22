Universidade do Estado do Rio de Janeiro - UERJ.
Instituto Politécnico - IPRJ.
Programa de Pós-graduação em Modelagem Computacional - PPGMC - Doutorado.
EXPERIMENTO ATLAS - Reconstrução de sinal pelo método baseado no Estimador de Máxima Verossimilhança (Maximum Likelihood Estimator - MLE) com pré-processamento por Análise de Componentes Independentes (Independent Component Analysis - ICA).
Autor: Guilherme Barroso Morett.
Data: 22 de novembro de 2025.

O objetivo desses códigos é realizar uma análise estatística do erro de estimação da amplitude pelo Estimador de Máxima Verossimilhança (Maximum Likelihood Estimator - MLE) com pré-processamento por Análise de Componentes Independentes (Independent Component Analysis - ICA) para um único canal de leitura com diferentes casos de operação. 
A função objetivo é dada pelo produtório da probabilidades marginais dos componentes independentes dos ruídos.
O esperado é que a dispersão com o pré-processamento seja menor do que o MLE gaussiano, principalmente para ocupações altas.

Glossário:

Ocupação: termo utilizado para designar a probabilidade de determinado canal de leitura receber uma informação dada uma colisão.
HL-LHC: atualização do Grande Colisor de Hádrons (Large Hadron Collider - LHC) para operar com feixes de partículas mais densos, o que ocasiona uma alta taxa de colisão. No trabalho foram analisadas a ocupação de 0 a 100, com incremento de 10.

Sinais: as amostras de sinais foram simuladas a cada instante de colisão (25 nanossegundos) que correspondem a informação recebida no canal de leitura. Sendo assim, há ruídos presentes tanto da eletrônica do equipamento tanto como do efeito de empilhamento de sinais.

Janelamento: quantidade de amostras empregadas no processo de estimação. No trabalho empregados os janelamento de 7 a 19, com incremento de 2.

Técnica de validação cruzada K-Fold: técnica responsável por separa o conjunto de dados em dados de treino e teste. A etapa de treino consiste no cálculo dos pesos do método, enquanto o teste está relacionado com o cálculo do erro de estimação.

Amplitude: parâmetro que representa o pico do pulso de sinal. A sua estimação é importante, pois o seu valor é proporcional a energia depositada no canal de leitura.

Fase: defasagem em nanosegundos da amostra central do pico do sinal (amplitude).

Pedestal: linha de base do pulso de sinal. É emprega na etapa de conversão do sinal analógico para o digital, de amneira que não haja valores negativos em ADC COunt.

Pulso de sinal: o seu formato depende do janelamento escolhido. Para o número mínimo de sete amostras, o tempo para a obtenção do pulso é de cerca de 150 ns.

Erro de estimação da amplitude: resíduo entre a amplitude de referência e a estimada.

Configurações dos parâmetros no Pulse Generator:
Número total de amostras: 2000000.
Amplitude: distribuição exponencial de média 100 ADC Count.
Fase: distribuição uniforme de inteiros no intervalo de -5 a 5 ns.
Pedestal: valor constante de 30 ADC Count.
Nível de deformação: 0,01 ADC Count.

Arquivos presentes:

Dados_OC_Free_Running: a pasta contém arquivos em texto simulados computacionalmente para cada ocupação.

K_Fold_Amplitude_Desvio_padrao_Dados_Estatisticos_ICA_MLE: pasta que armazena os resultados em arquivos texto dos dados estatísticos do desvio padrão do erro de estimação da amplitude pelo método ICA+MLE.

K_Fold_Amplitude_Media_Dados_Estatisticos_ICA_MLE: pasta que armazena os resultados em arquivos texto dos dados estatísticos da média do erro de estimação da amplitude pelo método ICA+MLE.

K_Fold_Amplitude_Variancia_Dados_Estatisticos_ICA_MLE: pasta que armazena os resultados em arquivos texto dos dados estatísticos da variância do erro de estimação da amplitude pelo método ICA+MLE.

calculo_erro_estimacao_ICA_MLE.py:
função para o cálculo do erro de estimação da amplitude pelo método ICA+MLE, 
função para o cálculo dos dados estatísticos do erro de estimação da amplitude pelo método ICA+MLE.

calculo_MI_ICA.py:
função para calcular a matriz de informação mútua entre as variáveis aleatórias discretas,
função para o cálculo da informação mútua total.

funcao_pulso_referencia_e_derivada_ICA_MLE.py:
função para a definição do vetor pulso de referência,
função para a definição do vetor da derivada temporal do pulso de referência.

grafico_k_fold_ICA_MLE.py:
função para a leitura dos dados estatísticos da validação cruzada K-Fold para a estimação da amplitude pelo método MLE com pré-processamento ICA,
instrução para a construção do gráfico tipo A da validação cruzada K-Fold para a estimação da amplitude pelo método MLE com pré-processamento ICA,
instrução para a construção do gráfico tipo B da validação cruzada K-Fold para a estimação da amplitude pelo método MLE com pré-processamento ICA,
instrução principal do código.

histograma_erro_estimacao_ICA_MLE.py:
instrução para o plote do histograma do tipo A do erro de estimação da amplitude pelo método MLE com pré-processamento ICA,
instrução para o plote do histograma do tipo B do erro de estimação da amplitude pelo método MLE com pré-processamento ICA,
função para o cálculo dos dados estatísticos do erro de estimação pelo método MLE com pré-processamento ICA,
instrução principal.

histograma_variavel_aleatoria_ICA_MLE.py:
instrução para o plote do histograma da função de densidade de probabilidade (PDF) marginal de uma variável aleatória,
instrução para o plote do histograma tridimensional da função de densidade de probabilidade (PDF) conjunta de duas variáveis aleatórias,
instrução para o plote do mapa de calor da função de densidade de probabilidade (PDF) conjunta de duas variáveis aleatórias,
instrução principal.

k_fold_ICA_MLE.py:
instrução para salvar em arquivos os dados estatísticos pela validação cruzada k-Fold para a estimação da amplitude pelo MLE com pré-processamento ICA,
instrução da validação cruzada K-Fold para a estimação da amplitude pelo método MLE com pré-processamento ICA,
instrução principal.

leitura_dados_OC_ICA_MLE.py:
função para a leitura dos dados de ocupação,
função para a retirada do pedestal dos dados de sinais,
função para a obtenção dos vetores de sinais, amplitude e fase de referência,
função para obter a matriz janelada de amostras de sinais,
função para obter o vetor janelado de parâmetro de referência,
função para separação em dados de treino e teste.

leitura_dados_ruidos_ICA_MLE.py:
função para a leitura dos dados de ruídos de acordo com a ocupação,
função para a organização dos dados de ruídos de acordo com o janelamento,
função para separação em dados de treino e teste,
função para a construção da matriz de covariância,
função para a construção da matriz de covariância como identidade.
função para o cálculo da média das amostras de ruídos.

metodo_ICA_MLE.py:
função para o cálculo dos pesos do método MLE gaussiano,
função para a aplicação do método MLE gaussiano para obter a estimativa da amplitude,
função objetivo para a aplicação do método MLE com pré-processamento ICA,
função para aplicação do método MLE com pré-processamento ICA.

PDF_variavel_aleatoria_ICA_MLE.py:
função para obter a função de densidade de probabilidade (PDF) marginal discreta (avaliada nos pontos centrais dos bins) para a construção do histograma de uma variável aleatória,
função para calcular a função de densidade de probabilidade (PDF) marginal de uma variável aleatória em qualquer ponto x,
função para calcular a função de densidade de probabilidade (PDF) conjunta de duas variáveis aleatórias,
função para calcular a função de densidade de probabilidade (PDF) conjunta de duas variáveis aleatórias em qualquer ponto (x1, x2),
função para obter a PDF marginal interpolada de variáveis aleatórias,
função para obter a PDF conjunta interpolada de variáveis aleatórias.


