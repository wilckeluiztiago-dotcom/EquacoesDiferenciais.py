"""
Módulo de Equações Diferenciais Wilcke
=======================================

Novas equações diferenciais inventadas pelo autor para modelagem
avançada de crescimento populacional:

1. Modelo Wilcke-Estocástico com Saltos de Lévy
2. Modelo Wilcke-Memória (Integro-Diferencial)
3. Modelo Wilcke-Fracionário Multi-Ordem
4. Modelo Wilcke-Acoplado Espacial-Temporal
5. Modelo Wilcke-Híbrido com Regimes

Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Callable, Tuple, Optional, List
from dataclasses import dataclass
from scipy.special import gamma as funcao_gamma
from scipy.integrate import quad
import warnings


@dataclass
class EstadoModelo:
    """Estado do modelo em um instante de tempo."""
    tempo: float
    populacao: float
    memoria: Optional[np.ndarray] = None
    estado_regime: Optional[int] = None
    historico: Optional[List[float]] = None


class ModeloWilckeEstocasticoLevy:
    """
    Modelo Wilcke-Estocástico com Saltos de Lévy
    =============================================
    
    Equação Diferencial Estocástica:
    
    dP(t) = r*P(t)*(1 - P(t)/K)*dt + σ*P(t)*dW(t) + γ*P(t⁻)*dL(t)
    
    Onde:
        - P(t): população no tempo t
        - r: taxa intrínseca de crescimento
        - K: capacidade de suporte
        - σ: volatilidade do processo Browniano
        - W(t): processo de Wiener (movimento Browniano)
        - γ: intensidade dos saltos
        - L(t): processo de Lévy (saltos)
        
    Este modelo captura:
        1. Crescimento logístico determinístico
        2. Flutuações contínuas (ruído Browniano)
        3. Eventos extremos discretos (saltos de Lévy)
        
    Inovação: Combinação de EDOs logísticas com processos de Lévy
    para capturar eventos populacionais catastróficos (epidemias,
    desastres naturais, migrações em massa).
    """
    
    def __init__(
        self,
        taxa_crescimento: float = 0.03,
        capacidade_suporte: float = 100000.0,
        volatilidade: float = 0.05,
        intensidade_levy: float = 0.1,
        tamanho_medio_salto: float = 0.02,
        desvio_salto: float = 0.01,
        indice_estabilidade_levy: float = 1.5,
        populacao_inicial: float = 1000.0
    ):
        """
        Inicializa o modelo Wilcke-Estocástico com Lévy.
        
        Args:
            taxa_crescimento: r - taxa de crescimento
            capacidade_suporte: K - capacidade máxima
            volatilidade: σ - volatilidade Browniana
            intensidade_levy: λ - taxa de chegada de saltos
            tamanho_medio_salto: μ_J - tamanho médio dos saltos
            desvio_salto: σ_J - desvio padrão dos saltos
            indice_estabilidade_levy: α - índice de estabilidade (0 < α ≤ 2)
            populacao_inicial: P₀
        """
        self.taxa_crescimento = taxa_crescimento
        self.capacidade_suporte = capacidade_suporte
        self.volatilidade = volatilidade
        self.intensidade_levy = intensidade_levy
        self.tamanho_medio_salto = tamanho_medio_salto
        self.desvio_salto = desvio_salto
        self.indice_estabilidade = indice_estabilidade_levy
        self.populacao_inicial = populacao_inicial
        
        self.nome = "Modelo Wilcke-Estocástico com Saltos de Lévy"
        
    def drift(self, tempo: float, populacao: float) -> float:
        """
        Termo de drift (parte determinística).
        
        μ(P) = r*P*(1 - P/K)
        
        Args:
            tempo: Tempo atual
            populacao: População atual
            
        Returns:
            Valor do drift
        """
        r = self.taxa_crescimento
        K = self.capacidade_suporte
        return r * populacao * (1 - populacao / K)
    
    def difusao(self, tempo: float, populacao: float) -> float:
        """
        Termo de difusão (volatilidade).
        
        σ(P) = σ*P
        
        Args:
            tempo: Tempo atual
            populacao: População atual
            
        Returns:
            Valor da difusão
        """
        return self.volatilidade * populacao
    
    def gerar_salto_levy(self, rng: np.random.Generator) -> float:
        """
        Gera um salto do processo de Lévy.
        
        Utiliza distribuição estável com índice de estabilidade α.
        
        Args:
            rng: Gerador de números aleatórios
            
        Returns:
            Tamanho do salto
        """
        # Aproximação usando distribuição normal composta
        alpha = self.indice_estabilidade
        
        # Método de Chambers-Mallows-Stuck para variáveis α-estáveis
        U = rng.uniform(-np.pi/2, np.pi/2)
        W = rng.exponential(1.0)
        
        if alpha == 1:
            X = np.tan(U)
        else:
            X = np.sin(alpha * U) / (np.cos(U) ** (1/alpha))
            X *= (np.cos(U - alpha * U) / W) ** ((1-alpha)/alpha)
        
        # Escalar pelo tamanho médio e desvio
        salto = self.tamanho_medio_salto + self.desvio_salto * X
        
        return salto
    
    def simular_passo(
        self,
        tempo: float,
        populacao: float,
        dt: float,
        rng: np.random.Generator
    ) -> Tuple[float, bool]:
        """
        Simula um passo da SDE usando Euler-Maruyama com saltos.
        
        Args:
            tempo: Tempo atual
            populacao: População atual
            dt: Passo de tempo
            rng: Gerador de números aleatórios
            
        Returns:
            (nova_populacao, ocorreu_salto)
        """
        # Termo determinístico
        drift_val = self.drift(tempo, populacao) * dt
        
        # Termo difusivo (ruído Browniano)
        dW = rng.normal(0, np.sqrt(dt))
        difusao_val = self.difusao(tempo, populacao) * dW
        
        # Verificar se ocorre salto
        prob_salto = self.intensidade_levy * dt
        ocorreu_salto = rng.random() < prob_salto
        
        salto_val = 0.0
        if ocorreu_salto:
            tamanho_salto = self.gerar_salto_levy(rng)
            salto_val = tamanho_salto * populacao
        
        # Nova população
        nova_populacao = populacao + drift_val + difusao_val + salto_val
        
        # Garantir população não-negativa
        nova_populacao = max(0.0, nova_populacao)
        
        return nova_populacao, ocorreu_salto
    
    def equacao_fokker_planck_levy(self) -> str:
        """
        Retorna a equação de Fokker-Planck-Lévy associada.
        
        Para a SDE dP = μ(P)dt + σ(P)dW + γP⁻dL, a equação de
        Fokker-Planck generalizada (PIDE) é:
        
        ∂p/∂t = -∂(μ*p)/∂P + (1/2)∂²(σ²*p)/∂P² + ∫[p(P-z) - p(P)]ν(dz)
        
        onde ν é a medida de Lévy.
        """
        return (
            "∂p(P,t)/∂t = -∂[r*P*(1-P/K)*p]/∂P + "
            "(σ²/2)*∂²[P²*p]/∂P² + "
            "λ*∫[p(P-γPz,t) - p(P,t)]ν_α(dz)"
        )


class ModeloWilckeMemoria:
    """
    Modelo Wilcke-Memória (Integro-Diferencial)
    ============================================
    
    Equação Integro-Diferencial:
    
    dP(t)/dt = r*P(t)*(1 - (1/K)*∫₀ᵗ w(t-s)*P(s)ds) - δ*P(t)
    
    Onde:
        - P(t): população no tempo t
        - r: taxa de crescimento base
        - K: capacidade de suporte efetiva
        - w(τ): kernel de memória (peso do histórico)
        - δ: taxa de mortalidade natural
        
    Kernel de memória (exponencial):
        w(τ) = (1/τ_m)*exp(-τ/τ_m)
        
    Kernel de memória (lei de potência - memória longa):
        w(τ) = (β-1)/τ_m * (1 + τ/τ_m)^(-β)
        
    Este modelo captura:
        1. Dependência do crescimento em estados passados
        2. Efeitos de atraso na competição por recursos
        3. Memória ecológica do ambiente
        
    Inovação: Modelo não-Markoviano que considera o histórico
    completo da população para determinar a dinâmica atual.
    """
    
    def __init__(
        self,
        taxa_crescimento: float = 0.03,
        capacidade_suporte: float = 100000.0,
        tempo_memoria: float = 10.0,
        taxa_mortalidade: float = 0.01,
        tipo_kernel: str = 'exponencial',
        expoente_lei_potencia: float = 1.5,
        populacao_inicial: float = 1000.0
    ):
        """
        Inicializa o modelo Wilcke-Memória.
        
        Args:
            taxa_crescimento: r - taxa de crescimento
            capacidade_suporte: K - capacidade de suporte
            tempo_memoria: τ_m - escala de tempo da memória
            taxa_mortalidade: δ - mortalidade natural
            tipo_kernel: 'exponencial' ou 'lei_potencia'
            expoente_lei_potencia: β para kernel de lei de potência
            populacao_inicial: P₀
        """
        self.taxa_crescimento = taxa_crescimento
        self.capacidade_suporte = capacidade_suporte
        self.tempo_memoria = tempo_memoria
        self.taxa_mortalidade = taxa_mortalidade
        self.tipo_kernel = tipo_kernel
        self.expoente_lei_potencia = expoente_lei_potencia
        self.populacao_inicial = populacao_inicial
        
        self.nome = f"Modelo Wilcke-Memória ({tipo_kernel})"
        
        # Histórico da população
        self.historico_tempo: List[float] = []
        self.historico_populacao: List[float] = []
    
    def kernel_memoria(self, tau: float) -> float:
        """
        Calcula o kernel de memória w(τ).
        
        Args:
            tau: Diferença de tempo (τ = t - s)
            
        Returns:
            Peso do kernel no atraso τ
        """
        tau_m = self.tempo_memoria
        
        if tau < 0:
            return 0.0
            
        if self.tipo_kernel == 'exponencial':
            # Kernel exponencial: memória curta
            return (1.0 / tau_m) * np.exp(-tau / tau_m)
        
        elif self.tipo_kernel == 'lei_potencia':
            # Kernel lei de potência: memória longa
            beta = self.expoente_lei_potencia
            return ((beta - 1) / tau_m) * (1 + tau / tau_m) ** (-beta)
        
        else:
            raise ValueError(f"Tipo de kernel desconhecido: {self.tipo_kernel}")
    
    def integral_memoria(
        self,
        tempo_atual: float,
        vetor_tempo: np.ndarray,
        vetor_populacao: np.ndarray
    ) -> float:
        """
        Calcula a integral de memória ∫₀ᵗ w(t-s)*P(s)ds.
        
        Args:
            tempo_atual: Tempo atual t
            vetor_tempo: Array de tempos históricos
            vetor_populacao: Array de populações históricas
            
        Returns:
            Valor da integral de memória
        """
        if len(vetor_tempo) < 2:
            return vetor_populacao[-1] if len(vetor_populacao) > 0 else 0.0
        
        integral = 0.0
        
        for i in range(len(vetor_tempo) - 1):
            t_i = vetor_tempo[i]
            t_i1 = vetor_tempo[i + 1]
            P_i = vetor_populacao[i]
            P_i1 = vetor_populacao[i + 1]
            
            # Regra do trapézio
            tau_i = tempo_atual - t_i
            tau_i1 = tempo_atual - t_i1
            
            w_i = self.kernel_memoria(tau_i)
            w_i1 = self.kernel_memoria(tau_i1)
            
            # Integral parcial
            dt = t_i1 - t_i
            integral += 0.5 * (w_i * P_i + w_i1 * P_i1) * dt
        
        return integral
    
    def derivada(
        self,
        tempo: float,
        populacao: float,
        vetor_tempo: np.ndarray,
        vetor_populacao: np.ndarray
    ) -> float:
        """
        Calcula dP/dt usando a integral de memória.
        
        Args:
            tempo: Tempo atual
            populacao: População atual
            vetor_tempo: Histórico de tempos
            vetor_populacao: Histórico de populações
            
        Returns:
            Taxa de variação da população
        """
        r = self.taxa_crescimento
        K = self.capacidade_suporte
        delta = self.taxa_mortalidade
        
        # Integral de memória
        I_memoria = self.integral_memoria(tempo, vetor_tempo, vetor_populacao)
        
        # Termo de crescimento com memória
        termo_crescimento = r * populacao * (1 - I_memoria / K)
        
        # Termo de mortalidade
        termo_mortalidade = delta * populacao
        
        return termo_crescimento - termo_mortalidade
    
    def funcao_resposta_memoria(self, freq: float) -> complex:
        """
        Calcula a transformada de Fourier do kernel (função de resposta).
        
        Para kernel exponencial: ŵ(ω) = 1/(1 + iωτ_m)
        
        Args:
            freq: Frequência angular ω
            
        Returns:
            Valor complexo da função de resposta
        """
        tau_m = self.tempo_memoria
        
        if self.tipo_kernel == 'exponencial':
            return 1.0 / (1 + 1j * freq * tau_m)
        else:
            # Aproximação para lei de potência
            beta = self.expoente_lei_potencia
            return (1 + 1j * freq * tau_m) ** (1 - beta)


class ModeloWilckeFracionario:
    """
    Modelo Wilcke-Fracionário Multi-Ordem
    ======================================
    
    Equação Diferencial Fracionária:
    
    D_t^α P(t) + β*D_t^γ P(t) = r*P*(1 - (P/K)^θ) - μ*P²/(P + h)
    
    Onde:
        - D_t^α: derivada fracionária de Caputo de ordem α
        - D_t^γ: derivada fracionária de ordem γ
        - α, γ ∈ (0, 2): ordens fracionárias
        - β: peso da segunda derivada fracionária
        - θ: expoente de não-linearidade
        - μ: taxa de predação/remoção
        - h: constante de meia saturação
        
    Este modelo captura:
        1. Memória de longo alcance (comportamento não-local)
        2. Dinâmica anômala (sub-difusão ou super-difusão)
        3. Heterogeneidade espacial implícita
        
    Inovação: Uso de múltiplas ordens fracionárias para capturar
    diferentes escalas temporais de memória ecológica.
    """
    
    def __init__(
        self,
        ordem_alpha: float = 0.95,
        ordem_gamma: float = 0.7,
        peso_beta: float = 0.1,
        taxa_crescimento: float = 0.03,
        capacidade_suporte: float = 100000.0,
        expoente_theta: float = 1.0,
        taxa_predacao: float = 0.02,
        constante_saturacao: float = 500.0,
        populacao_inicial: float = 1000.0
    ):
        """
        Inicializa o modelo Wilcke-Fracionário.
        
        Args:
            ordem_alpha: α - primeira ordem fracionária
            ordem_gamma: γ - segunda ordem fracionária
            peso_beta: β - peso da segunda derivada
            taxa_crescimento: r - taxa de crescimento
            capacidade_suporte: K - capacidade de suporte
            expoente_theta: θ - expoente de não-linearidade
            taxa_predacao: μ - taxa de predação
            constante_saturacao: h - constante de saturação
            populacao_inicial: P₀
        """
        # Validação das ordens fracionárias
        if not 0 < ordem_alpha <= 2:
            raise ValueError("Ordem α deve estar em (0, 2]")
        if not 0 < ordem_gamma <= 2:
            raise ValueError("Ordem γ deve estar em (0, 2]")
            
        self.alpha = ordem_alpha
        self.gamma = ordem_gamma
        self.beta = peso_beta
        self.taxa_crescimento = taxa_crescimento
        self.capacidade_suporte = capacidade_suporte
        self.theta = expoente_theta
        self.taxa_predacao = taxa_predacao
        self.constante_saturacao = constante_saturacao
        self.populacao_inicial = populacao_inicial
        
        self.nome = f"Modelo Wilcke-Fracionário (α={ordem_alpha}, γ={ordem_gamma})"
    
    def funcao_nao_linear(self, populacao: float) -> float:
        """
        Calcula o termo não-linear do lado direito.
        
        f(P) = r*P*(1 - (P/K)^θ) - μ*P²/(P + h)
        
        Args:
            populacao: População atual
            
        Returns:
            Valor do termo não-linear
        """
        r = self.taxa_crescimento
        K = self.capacidade_suporte
        theta = self.theta
        mu = self.taxa_predacao
        h = self.constante_saturacao
        
        # Termo logístico generalizado
        if populacao > 0:
            termo_logistico = r * populacao * (1 - (populacao / K) ** theta)
        else:
            termo_logistico = 0.0
        
        # Termo de predação (tipo Holling II)
        termo_predacao = mu * populacao ** 2 / (populacao + h)
        
        return termo_logistico - termo_predacao
    
    def coeficientes_grunwald_letnikov(
        self,
        ordem: float,
        n_termos: int
    ) -> np.ndarray:
        """
        Calcula coeficientes de Grünwald-Letnikov para derivada fracionária.
        
        w_j = (-1)^j * C(α, j) = Γ(j-α) / (Γ(-α) * Γ(j+1))
        
        Args:
            ordem: Ordem da derivada fracionária
            n_termos: Número de termos
            
        Returns:
            Array de coeficientes
        """
        coefs = np.zeros(n_termos)
        coefs[0] = 1.0
        
        for j in range(1, n_termos):
            coefs[j] = coefs[j-1] * (j - 1 - ordem) / j
            
        return coefs
    
    def derivada_fracionaria_caputo(
        self,
        vetor_tempo: np.ndarray,
        vetor_funcao: np.ndarray,
        ordem: float,
        indice: int
    ) -> float:
        """
        Calcula derivada fracionária de Caputo numericamente.
        
        D_t^α f(t) = (1/Γ(n-α)) * ∫₀ᵗ f^(n)(s)/(t-s)^(α-n+1) ds
        
        Usando discretização de Grünwald-Letnikov:
        D_t^α f(t) ≈ (1/h^α) * Σⱼ w_j * f(t - j*h)
        
        Args:
            vetor_tempo: Array de tempos
            vetor_funcao: Array de valores da função
            ordem: Ordem da derivada
            indice: Índice do ponto atual
            
        Returns:
            Valor aproximado da derivada fracionária
        """
        if indice < 1:
            return 0.0
            
        h = vetor_tempo[1] - vetor_tempo[0]  # Passo uniforme
        n_termos = min(indice + 1, 1000)  # Limitar para eficiência
        
        # Coeficientes de GL
        coefs = self.coeficientes_grunwald_letnikov(ordem, n_termos)
        
        # Soma ponderada
        soma = 0.0
        for j in range(n_termos):
            if indice - j >= 0:
                soma += coefs[j] * vetor_funcao[indice - j]
        
        return soma / (h ** ordem)
    
    def funcao_mittag_leffler(
        self,
        z: float,
        alpha: float,
        beta: float = 1.0,
        n_termos: int = 100
    ) -> float:
        """
        Calcula função de Mittag-Leffler E_{α,β}(z).
        
        E_{α,β}(z) = Σₖ z^k / Γ(αk + β)
        
        Essencial para soluções de EDFs.
        
        Args:
            z: Argumento
            alpha: Parâmetro α
            beta: Parâmetro β
            n_termos: Número de termos da série
            
        Returns:
            Valor da função de Mittag-Leffler
        """
        resultado = 0.0
        
        for k in range(n_termos):
            termo = (z ** k) / funcao_gamma(alpha * k + beta)
            resultado += termo
            
            # Critério de convergência
            if abs(termo) < 1e-16:
                break
        
        return resultado
    
    def solucao_linear_analitica(
        self,
        vetor_tempo: np.ndarray,
        lambda_param: float = -0.1
    ) -> np.ndarray:
        """
        Solução analítica para caso linear: D_t^α P = λP.
        
        P(t) = P₀ * E_α(λ*t^α)
        
        Args:
            vetor_tempo: Array de tempos
            lambda_param: Parâmetro λ
            
        Returns:
            Array de populações
        """
        P0 = self.populacao_inicial
        alpha = self.alpha
        
        populacao = np.zeros_like(vetor_tempo)
        
        for i, t in enumerate(vetor_tempo):
            z = lambda_param * (t ** alpha)
            populacao[i] = P0 * self.funcao_mittag_leffler(z, alpha)
        
        return populacao


class ModeloWilckeAcoplado:
    """
    Modelo Wilcke-Acoplado Espacial-Temporal
    =========================================
    
    Equação Diferencial Parcial Estocástica:
    
    ∂P/∂t = D*∇²P + r*P*(1 - P/K(x)) + σ(x)*P*Ẇ(t,x)
    
    Onde:
        - P(x,t): densidade populacional no ponto x e tempo t
        - D: coeficiente de difusão
        - ∇²: operador Laplaciano
        - K(x): capacidade de suporte dependente do espaço
        - σ(x): volatilidade espacialmente variável
        - Ẇ(t,x): campo de ruído branco espaço-temporal
        
    Este modelo captura:
        1. Difusão espacial da população
        2. Heterogeneidade espacial do ambiente
        3. Ruído estocástico correlacionado espacialmente
        
    Inovação: EDPE com ruído colorido espacialmente e capacidade
    de suporte variável para modelar paisagens heterogêneas.
    """
    
    def __init__(
        self,
        coeficiente_difusao: float = 0.1,
        taxa_crescimento: float = 0.03,
        capacidade_media: float = 100000.0,
        variacao_capacidade: float = 0.2,
        volatilidade_media: float = 0.05,
        tamanho_dominio: float = 100.0,
        numero_pontos: int = 100,
        condicao_contorno: str = 'neumann'
    ):
        """
        Inicializa o modelo Wilcke-Acoplado.
        
        Args:
            coeficiente_difusao: D - difusão
            taxa_crescimento: r - crescimento
            capacidade_media: K₀ - capacidade média
            variacao_capacidade: amplitude da variação de K(x)
            volatilidade_media: σ₀ - volatilidade base
            tamanho_dominio: L - tamanho do domínio espacial
            numero_pontos: N - discretização espacial
            condicao_contorno: 'neumann' ou 'dirichlet'
        """
        self.D = coeficiente_difusao
        self.r = taxa_crescimento
        self.K0 = capacidade_media
        self.var_K = variacao_capacidade
        self.sigma0 = volatilidade_media
        self.L = tamanho_dominio
        self.N = numero_pontos
        self.condicao_contorno = condicao_contorno
        
        # Discretização espacial
        self.dx = tamanho_dominio / (numero_pontos - 1)
        self.x = np.linspace(0, tamanho_dominio, numero_pontos)
        
        # Capacidade de suporte heterogênea
        self.K_x = self._gerar_capacidade_heterogenea()
        
        # Volatilidade espacial
        self.sigma_x = self._gerar_volatilidade_espacial()
        
        self.nome = "Modelo Wilcke-Acoplado Espacial-Temporal"
    
    def _gerar_capacidade_heterogenea(self) -> np.ndarray:
        """
        Gera campo de capacidade de suporte K(x).
        
        Usa soma de senoides para criar variação suave.
        """
        x = self.x
        K0 = self.K0
        var = self.var_K
        L = self.L
        
        # Variação determinística suave
        K_x = K0 * (1 + var * np.sin(2 * np.pi * x / L) * np.cos(4 * np.pi * x / L))
        
        return np.maximum(K_x, K0 * 0.1)  # Garantir mínimo positivo
    
    def _gerar_volatilidade_espacial(self) -> np.ndarray:
        """
        Gera campo de volatilidade σ(x).
        
        Maior volatilidade nas bordas do domínio.
        """
        x = self.x
        sigma0 = self.sigma0
        L = self.L
        
        # Volatilidade maior nas bordas
        distancia_centro = np.abs(x - L/2) / (L/2)
        sigma_x = sigma0 * (1 + 0.5 * distancia_centro)
        
        return sigma_x
    
    def laplaciano(self, P: np.ndarray) -> np.ndarray:
        """
        Calcula ∇²P usando diferenças finitas.
        
        Args:
            P: Array de populações nos pontos espaciais
            
        Returns:
            Array do Laplaciano
        """
        dx2 = self.dx ** 2
        lap = np.zeros_like(P)
        
        # Pontos interiores
        lap[1:-1] = (P[:-2] - 2*P[1:-1] + P[2:]) / dx2
        
        # Condições de contorno
        if self.condicao_contorno == 'neumann':
            # Fluxo zero nas bordas
            lap[0] = (P[1] - P[0]) / dx2
            lap[-1] = (P[-2] - P[-1]) / dx2
        else:  # Dirichlet
            lap[0] = 0
            lap[-1] = 0
        
        return lap
    
    def derivada_espacial(
        self,
        tempo: float,
        P: np.ndarray,
        ruido_espacial: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """
        Calcula ∂P/∂t para todos os pontos espaciais.
        
        Args:
            tempo: Tempo atual
            P: Array de populações
            ruido_espacial: Ruído no espaço (opcional)
            
        Returns:
            Array de derivadas temporais
        """
        D = self.D
        r = self.r
        K_x = self.K_x
        
        # Termo de difusão
        difusao = D * self.laplaciano(P)
        
        # Termo de reação (logístico espacial)
        reacao = r * P * (1 - P / K_x)
        
        # Termo estocástico (se fornecido)
        if ruido_espacial is not None:
            estocastico = self.sigma_x * P * ruido_espacial
        else:
            estocastico = 0
        
        return difusao + reacao + estocastico
    
    def condicao_inicial_gaussiana(
        self,
        centro: float,
        largura: float,
        amplitude: float
    ) -> np.ndarray:
        """
        Gera condição inicial Gaussiana.
        
        Args:
            centro: Centro da Gaussiana
            largura: Largura (desvio padrão)
            amplitude: Amplitude máxima
            
        Returns:
            Array de população inicial
        """
        x = self.x
        return amplitude * np.exp(-((x - centro) ** 2) / (2 * largura ** 2))


class ModeloWilckeHibridoRegimes:
    """
    Modelo Wilcke-Híbrido com Troca de Regimes
    ===========================================
    
    Equação com Mudança de Regime Markoviano:
    
    dP(t) = μ_{S(t)}(P)*dt + σ_{S(t)}(P)*dW(t)
    
    Onde S(t) é uma cadeia de Markov com estados:
        Estado 1: Crescimento Normal
        Estado 2: Crise/Declínio
        Estado 3: Boom Populacional
        
    Matriz de transição Q determina as probabilidades de mudança.
    
    Este modelo captura:
        1. Diferentes regimes de crescimento populacional
        2. Transições abruptas entre regimes
        3. Dinâmica não-estacionária
        
    Inovação: Modelo de regime switching aplicado à dinâmica
    populacional com calibração baseada em dados históricos.
    """
    
    def __init__(
        self,
        parametros_regime1: dict = None,
        parametros_regime2: dict = None,
        parametros_regime3: dict = None,
        matriz_transicao: np.ndarray = None,
        populacao_inicial: float = 1000.0,
        regime_inicial: int = 0
    ):
        """
        Inicializa o modelo com regimes.
        
        Args:
            parametros_regime1: Parâmetros para regime normal
            parametros_regime2: Parâmetros para regime de crise
            parametros_regime3: Parâmetros para regime de boom
            matriz_transicao: Matriz de taxas de transição
            populacao_inicial: P₀
            regime_inicial: Regime inicial (0, 1 ou 2)
        """
        # Parâmetros padrão para cada regime
        self.parametros_regimes = [
            parametros_regime1 or {'r': 0.03, 'K': 100000, 'sigma': 0.03},
            parametros_regime2 or {'r': -0.02, 'K': 50000, 'sigma': 0.08},
            parametros_regime3 or {'r': 0.08, 'K': 150000, 'sigma': 0.05}
        ]
        
        self.nomes_regimes = ['Normal', 'Crise', 'Boom']
        
        # Matriz de transição padrão (taxas por unidade de tempo)
        if matriz_transicao is None:
            self.matriz_Q = np.array([
                [-0.1, 0.05, 0.05],  # De Normal
                [0.15, -0.2, 0.05],  # De Crise
                [0.1, 0.02, -0.12]   # De Boom
            ])
        else:
            self.matriz_Q = matriz_transicao
        
        self.populacao_inicial = populacao_inicial
        self.regime_atual = regime_inicial
        self.n_regimes = 3
        
        self.nome = "Modelo Wilcke-Híbrido com Regimes"
    
    def drift_regime(self, populacao: float, regime: int) -> float:
        """
        Calcula drift para o regime especificado.
        
        Args:
            populacao: População atual
            regime: Índice do regime
            
        Returns:
            Valor do drift
        """
        params = self.parametros_regimes[regime]
        r = params['r']
        K = params['K']
        
        return r * populacao * (1 - populacao / K)
    
    def difusao_regime(self, populacao: float, regime: int) -> float:
        """
        Calcula difusão para o regime especificado.
        
        Args:
            populacao: População atual
            regime: Índice do regime
            
        Returns:
            Valor da difusão
        """
        params = self.parametros_regimes[regime]
        sigma = params['sigma']
        
        return sigma * populacao
    
    def probabilidade_transicao(self, dt: float) -> np.ndarray:
        """
        Calcula matriz de probabilidade de transição P(dt) = exp(Q*dt).
        
        Aproximação de primeira ordem: P ≈ I + Q*dt
        
        Args:
            dt: Intervalo de tempo
            
        Returns:
            Matriz de probabilidades de transição
        """
        from scipy.linalg import expm
        return expm(self.matriz_Q * dt)
    
    def simular_transicao_regime(
        self,
        regime_atual: int,
        dt: float,
        rng: np.random.Generator
    ) -> int:
        """
        Simula possível transição de regime.
        
        Args:
            regime_atual: Regime atual
            dt: Intervalo de tempo
            rng: Gerador aleatório
            
        Returns:
            Novo regime (pode ser o mesmo)
        """
        P_trans = self.probabilidade_transicao(dt)
        probs = P_trans[regime_atual, :]
        
        # Normalizar (correção numérica)
        probs = probs / probs.sum()
        
        # Sortear novo regime
        novo_regime = rng.choice(self.n_regimes, p=probs)
        
        return novo_regime
    
    def distribuicao_estacionaria(self) -> np.ndarray:
        """
        Calcula a distribuição estacionária dos regimes.
        
        Resolve π*Q = 0 com Σπ = 1.
        
        Returns:
            Vetor de probabilidades estacionárias
        """
        Q = self.matriz_Q.copy()
        n = self.n_regimes
        
        # Substituir última coluna por 1s (condição de normalização)
        A = np.vstack([Q.T[:-1], np.ones(n)])
        b = np.zeros(n)
        b[-1] = 1
        
        # Resolver sistema linear
        pi = np.linalg.lstsq(A, b, rcond=None)[0]
        
        return pi


# =============================================================================
# FUNÇÕES AUXILIARES
# =============================================================================

def criar_modelo_wilcke(
    tipo: str,
    parametros: dict = None
) -> object:
    """
    Factory para criar modelos Wilcke.
    
    Args:
        tipo: Tipo do modelo
        parametros: Dicionário de parâmetros
        
    Returns:
        Instância do modelo
    """
    modelos = {
        'estocastico_levy': ModeloWilckeEstocasticoLevy,
        'memoria': ModeloWilckeMemoria,
        'fracionario': ModeloWilckeFracionario,
        'acoplado': ModeloWilckeAcoplado,
        'hibrido_regimes': ModeloWilckeHibridoRegimes
    }
    
    if tipo.lower() not in modelos:
        raise ValueError(f"Modelo desconhecido: {tipo}. Opções: {list(modelos.keys())}")
    
    if parametros is None:
        parametros = {}
    
    return modelos[tipo.lower()](**parametros)


def listar_modelos_wilcke() -> list:
    """Retorna lista de modelos Wilcke disponíveis."""
    return [
        'estocastico_levy',
        'memoria',
        'fracionario',
        'acoplado',
        'hibrido_regimes'
    ]


def descrever_inovacoes() -> dict:
    """Retorna descrição das inovações de cada modelo."""
    return {
        'estocastico_levy': (
            "Combinação de EDO logística com processos de Lévy para "
            "capturar eventos populacionais catastróficos"
        ),
        'memoria': (
            "Modelo não-Markoviano que considera o histórico completo "
            "da população através de kernels de memória"
        ),
        'fracionario': (
            "Uso de múltiplas ordens fracionárias para capturar "
            "diferentes escalas temporais de memória ecológica"
        ),
        'acoplado': (
            "EDPE com ruído colorido espacialmente e capacidade de "
            "suporte variável para paisagens heterogêneas"
        ),
        'hibrido_regimes': (
            "Modelo de regime switching aplicado à dinâmica populacional "
            "com diferentes modos de crescimento"
        )
    }
