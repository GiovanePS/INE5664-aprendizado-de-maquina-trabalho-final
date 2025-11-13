# Projeto Final: Redes Neurais do Zero

O Projeto Final é o ponto culminante de nossa disciplina. O objetivo é que, em
grupos de até 3 estudantes, vocês apliquem o conhecimento teórico adquirido
para construir uma biblioteca Python para criação e treinamento de Redes
Neurais Multicamadas (MLP). Vocês devem implementar a biblioteca do zero, sem o
uso de frameworks de aprendizado de máquina, como TensorFlow, PyTorch e
Scikit-learn. O uso da biblioteca Numpy é permitido e incentivado para
operações básicas de álgebra linear (ex.: para inversão, transposição e
multiplicação de matrizes). Este trabalho prático, além dos aspectos
relacionados à aprendizado de máquina, requer habilidades de projeto e
implementação de software. Ele exige que vocês projetem uma API intuitiva, que
encapsule a complexidade interna da rede neural. Adicionalmente, este projeto
visa desenvolver suas competências socioemocionais, o que inclui distribuição
de tarefas, gestão de tempo e de conflitos.

## Requisitos Técnicos da Biblioteca

A implementação da biblioteca deve atender aos seguintes requisitos técnicos:

- **Arquitetura flexível**: permitir a construção de redes com diferentes números
de camadas, diferentes números de neurônios por camada, diferentes funções de
ativação por camada e diferentes funções de custo;
- **Inicialização de pesos**: implementar a inicialização de pesos e vieses;
- **Funções de ativação**: implementar pelo menos 6 funções de ativação distintas.
Lembrem-se de implementar as derivadas das funções para uso no backpropagation.
A função Identidade não conta para o atendimento deste requisito;
- **Funções de custo**: implementar pelo menos 2 funções de custo distintas;
- **Algoritmos para treinamento e predição**: a biblioteca deve obrigatoriamente
implementar os seguintes algoritmos:
    - **Feedforward**: para propagação direta dos dados;
    - **Backpropagation**: para cálculo dos gradientes;
    - **Gradiente descendente**: otimizador para atualização dos pesos e vieses.
- **Linguagem de programação**: a biblioteca deve ser implementada inteiramente em
Python.


# Entrega do Projeto

O projeto deve ser desenvolvido utilizando obrigatoriamente o repositório Git
da UFSC, o Códigos@UFSC. A entrega final do projeto consiste em fornecer o link
do repositório e a tag da versão do repositório que deve ser considerada para a
avaliação.

## Organização do repositório

O repositório do projeto deve estar devidamente organizado, contendo, pelo
menos, os seguintes elementos:

- Um arquivo README, formatado com Markdown, na raíz do repositório, incluindo
o título do projeto, os nomes dos integrantes da equipe acompanhados do seu
usuário no Códigos@UFSC, instruções completas de instalação e uso e uma
descrição da arquitetura da API. A inclusão de seções adicionais, como por
exemplo limitações da biblioteca, são incentivadas;
- O código-fonte completo da biblioteca, devidamente comentado e organizado,
seguindo os padrões de estilo PEP8;
- Um diretório contendo os conjuntos de dados e os notebooks utilizados na
apresentação do projeto, devidamente organizados. Os conjuntos de dados devem
estar pré-processados e prontos para o treinamento e avaliação dos modelos de
demonstração. Os notebooks devem possuir, além dos códigos de construção,
treinamento e avaliação dos modelos, documentação explicando cada etapa do
processo.

**IMPORTANTE**: mantenha o repositório como privado até a data da entrega da
atividade para evitar que outra equipe utilize parte ou todo o código
desenvolvido por vocês na sua entrega. A identificação de plágio entre projetos
pode acarretar na atribuição de nota ZERO a todos os envolvidos. Modifique a
visibilidade do seu repositório para público apenas após a entrega da tarefa no
Moodle.

# Critérios de Avaliação

A nota final do projeto consite de dois componentes principais: o código-fonte
(60%) e a apresentação oral (40%).

A avaliação do código-fonte levará em consideração o conteúdo do repositório
Git entregue, para a versão identificada pela tag informada. Quatro critérios
principais serão considerados na avaliação do código-fonte: funcionalidade e
requisitos técnicos (25%), qualidade do código (15%), design da API (10%) e
outros entregáveis (10%).

Na apresentação oral, cada grupo terá 10 minutos para demonstrar o uso de sua
biblioteca para construção de modelos de MLPs para três tarefas de aprendizado
supervisionado: regressão, classificação binária e classificação multiclasse.
As demonstrações devem ser feitas utilizando os conjuntos de dados e notebooks
incluídos no repositório Git do projeto. Após as demonstrações, haverá um
momento de arguição, de até 15 minutos, no qual o professor fará
questionamentos aos integrantes do grupo sobre o desenvolvimento do projeto. A
ordem das apresentações será definida por sorteio e divulgada antes da data de
entrega dos projetos. Todos os integrantes do grupo devem participar da
apresentação oral. Dois critérios principais serão considerados na avaliação da
apresentação: demonstração e justificativa (25%) e desempenho na arguição
(15%).

# Data da apresentação

- 03/12/2025, quarta-feira, 19:35.
