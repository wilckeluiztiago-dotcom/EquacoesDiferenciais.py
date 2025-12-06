# Equações Diferenciais Populacionais Estocásticas

Este projeto implementa e simula modelos avançados de crescimento populacional baseados em Equações Diferenciais Estocásticas (SDEs). O objetivo é modelar dinâmicas populacionais sob incerteza, incorporando diferentes tipos de ruído e eventos aleatórios.

**Autor:** Luiz Tiago Wilcke

## Funcionalidades

O sistema inclui implementações robustas dos seguintes modelos:

1.  **SDE Browniano (Crescimento Logístico Estocástico)**
    *   Modelo clássico com ruído branco gaussiano.
    *   Drift logístico: $dP = rP(1-P/K)dt + \sigma P dW$.

2.  **Processo de Ornstein-Uhlenbeck**
    *   Modelo de reversão à média.
    *   Útil para populações que flutuam em torno de um equilíbrio estável.
    *   Solução exata e simulação numérica.

3.  **SDE com Saltos (Jump-Diffusion de Merton)**
    *   Incorpora eventos discretos e súbitos (ex: epidemias, desastres naturais).
    *   Combina movimento Browniano contínuo com processo de Poisson para saltos.

4.  **SDE com Ruído Colorido**
    *   Modelo com ruído correlacionado no tempo (Processo de Ornstein-Uhlenbeck como ruído).
    *   Mais realista para ambientes onde as flutuações persistem por um tempo (memória ambiental).

## Estrutura do Projeto

*   `equacoes_estocasticas.py`: Núcleo do projeto. Contém as classes dos modelos SDE e o simulador numérico (Euler-Maruyama, Milstein).
*   `visualizacao.py`: Módulo para geração de gráficos profissionais e painéis de análise.
*   `test_equacoes.py`: Script de verificação e testes unitários dos modelos.
*   `gerar_graficos_sde.py`: Script para executar simulações em lote e gerar visualizações.
*   `graficos_sde/`: Diretório onde os gráficos gerados são salvos.

## Como Executar

### Pré-requisitos

*   Python 3.8+
*   NumPy
*   Matplotlib
*   SciPy

### Gerar Gráficos e Dados

Para rodar as simulações, gerar os gráficos demonstrativos e salvar os dados numéricos:

```bash
python3 gerar_graficos_sde.py
```

*   **Gráficos**: Salvos na pasta `graficos_sde`.
*   **Dados Numéricos**: Estatísticas (média, variância, percentis) salvas em CSV na pasta `resultados`.

### Executar Testes

Para verificar a integridade dos modelos numéricos:

```bash
python3 test_equacoes.py
```

## Detalhes Matemáticos

### Métodos Numéricos

*   **Euler-Maruyama**: Método padrão de ordem forte 0.5. Simples e robusto para a maioria dos casos.
*   **Milstein**: Método de ordem forte 1.0. Inclui correção de segunda ordem para maior precisão, especialmente quando a difusão depende do estado.
*   **Simulação Exata**: Disponível para o processo de Ornstein-Uhlenbeck, utilizando a distribuição condicional gaussiana.

### Interpretações Estocásticas

O código suporta e documenta as diferenças entre as interpretações de **Itô** e **Stratonovich**, permitindo a conversão correta dos termos de drift quando necessário.
