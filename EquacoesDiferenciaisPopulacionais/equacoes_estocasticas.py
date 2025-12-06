"""
Módulo de Equações Diferenciais Estocásticas
=============================================

Implementação de SDEs (Stochastic Differential Equations) para
modelagem de crescimento populacional com incerteza.

Inclui:
- SDE com ruído Browniano
- Processo de Ornstein-Uhlenbeck
- SDE com saltos de Poisson
- SDE com ruído colorido
- Interpretações de Itô e Stratonovich

Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Callable, Tuple, Optional, List
from dataclasses import dataclass
from scipy.special import gamma as funcao_gamma


@dataclass
class ResultadoSDE:
    """Container para resultados de simulação de SDE."""
    tempo: np.ndarray
    trajetorias: np.ndarray  # Shape: (n_simulacoes, n_passos)
    media: np.ndarray
    variancia: np.ndarray
    percentis: dict  # {percentil: array}
    parametros: dict


class SDEPopulacionalBrowniano:
    """
    SDE com Ruído Browniano para Crescimento Populacional
    ======================================================
    
    Equação Diferencial Estocástica:
    
    dP(t) = μ(P,t)*dt + σ(P,t)*dW(t)
    
    Onde:
        - μ(P,t): drift (tendência determinística)
        - σ(P,t): difusão (intensidade do ruído)
        - W(t): movimento Browniano padrão (processo de Wiener)
        
    Propriedades do Movimento Browniano:
        - W(0) = 0
        - Incrementos independentes
        - W(t) - W(s) ~ N(0, t-s)
        - Trajetórias contínuas quase certamente
    """
    
    def __init__(
        self,
        taxa_crescimento: float = 0.03,
        capacidade_suporte: float = 100000.0,
        volatilidade: float = 0.05,
        tipo_drift: str = 'logistico',
        tipo_difusao: str = 'geometrico',
        populacao_inicial: float = 1000.0
    ):
        """
        Inicializa a SDE populacional.
        
        Args:
            taxa_crescimento: Parâmetro r do drift
            capacidade_suporte: K - capacidade de suporte
            volatilidade: σ - intensidade do ruído
            tipo_drift: 'linear', 'logistico', 'gompertz'
            tipo_difusao: 'constante', 'linear', 'geometrico'
            populacao_inicial: P₀
        """
        self.r = taxa_crescimento
        self.K = capacidade_suporte
        self.sigma = volatilidade
        self.tipo_drift = tipo_drift
        self.tipo_difusao = tipo_difusao
        self.P0 = populacao_inicial
        
        self.nome = f"SDE Browniano ({tipo_drift}/{tipo_difusao})"
    
    def drift(self, populacao: float, tempo: float) -> float:
        """
        Calcula o drift μ(P,t).
        
        Args:
            populacao: População atual
            tempo: Tempo atual
            
        Returns:
            Valor do drift
        """
        r = self.r
        K = self.K
        
        if self.tipo_drift == 'linear':
            return r * populacao
        
        elif self.tipo_drift == 'logistico':
            return r * populacao * (1 - populacao / K)
        
        elif self.tipo_drift == 'gompertz':
            if populacao > 0:
                return r * populacao * np.log(K / populacao)
            return 0.0
        
        else:
            raise ValueError(f"Tipo de drift desconhecido: {self.tipo_drift}")
    
    def difusao(self, populacao: float, tempo: float) -> float:
        """
        Calcula a difusão σ(P,t).
        
        Args:
            populacao: População atual
            tempo: Tempo atual
            
        Returns:
            Valor da difusão
        """
        sigma = self.sigma
        
        if self.tipo_difusao == 'constante':
            return sigma
        
        elif self.tipo_difusao == 'linear':
            return sigma * populacao
        
        elif self.tipo_difusao == 'geometrico':
            return sigma * populacao
        
        else:
            raise ValueError(f"Tipo de difusão desconhecido: {self.tipo_difusao}")
    
    def derivada_difusao(self, populacao: float, tempo: float) -> float:
        """
        Calcula ∂σ/∂P (derivada da difusão).
        
        Necessário para correção de Itô-Stratonovich e método de Milstein.
        
        Args:
            populacao: População atual
            tempo: Tempo atual
            
        Returns:
            Derivada da difusão
        """
        if self.tipo_difusao in ['linear', 'geometrico']:
            return self.sigma
        else:
            return 0.0
    
    def euler_maruyama_passo(
        self,
        populacao: float,
        tempo: float,
        dt: float,
        dW: float
    ) -> float:
        """
        Um passo do método de Euler-Maruyama.
        
        P_{n+1} = P_n + μ(P_n)*dt + σ(P_n)*ΔW_n
        
        Args:
            populacao: População atual
            tempo: Tempo atual
            dt: Passo de tempo
            dW: Incremento Browniano (~ N(0, √dt))
            
        Returns:
            Nova população
        """
        mu = self.drift(populacao, tempo)
        sig = self.difusao(populacao, tempo)
        
        nova_populacao = populacao + mu * dt + sig * dW
        
        return max(0.0, nova_populacao)
    
    def milstein_passo(
        self,
        populacao: float,
        tempo: float,
        dt: float,
        dW: float
    ) -> float:
        """
        Um passo do método de Milstein (ordem forte 1.0).
        
        P_{n+1} = P_n + μ*dt + σ*ΔW + (1/2)*σ*(∂σ/∂P)*(ΔW² - dt)
        
        Args:
            populacao: População atual
            tempo: Tempo atual
            dt: Passo de tempo
            dW: Incremento Browniano
            
        Returns:
            Nova população
        """
        mu = self.drift(populacao, tempo)
        sig = self.difusao(populacao, tempo)
        dsig = self.derivada_difusao(populacao, tempo)
        
        # Termo de Euler-Maruyama
        euler = populacao + mu * dt + sig * dW
        
        # Correção de Milstein
        correcao = 0.5 * sig * dsig * (dW**2 - dt)
        
        nova_populacao = euler + correcao
        
        return max(0.0, nova_populacao)
    
    def equacao_fokker_planck(self) -> str:
        """
        Retorna a equação de Fokker-Planck associada.
        
        ∂p/∂t = -∂(μ*p)/∂P + (1/2)*∂²(σ²*p)/∂P²
        """
        return (
            "∂p(P,t)/∂t = -∂[μ(P)*p(P,t)]/∂P + "
            "(1/2)*∂²[σ²(P)*p(P,t)]/∂P²"
        )


class ProcessoOrnsteinUhlenbeck:
    """
    Processo de Ornstein-Uhlenbeck para Populações
    ================================================
    
    Equação:
    
    dP(t) = θ*(μ - P(t))*dt + σ*dW(t)
    
    Onde:
        - θ: taxa de reversão à média
        - μ: média de longo prazo
        - σ: volatilidade
        
    Este processo modela populações com tendência a retornar
    a um nível de equilíbrio μ.
    
    Propriedades:
        - Processo estacionário Gaussiano
        - E[P(t)] → μ quando t → ∞
        - Var[P(t)] → σ²/(2θ) quando t → ∞
    """
    
    def __init__(
        self,
        taxa_reversao: float = 0.1,
        media_longo_prazo: float = 50000.0,
        volatilidade: float = 5000.0,
        populacao_inicial: float = 30000.0
    ):
        """
        Inicializa o processo OU.
        
        Args:
            taxa_reversao: θ - velocidade de reversão
            media_longo_prazo: μ - nível médio
            volatilidade: σ - intensidade do ruído
            populacao_inicial: P₀
        """
        self.theta = taxa_reversao
        self.mu = media_longo_prazo
        self.sigma = volatilidade
        self.P0 = populacao_inicial
        
        self.nome = "Processo de Ornstein-Uhlenbeck"
    
    def drift(self, populacao: float) -> float:
        """Calcula o drift θ*(μ - P)."""
        return self.theta * (self.mu - populacao)
    
    def difusao(self) -> float:
        """Retorna a volatilidade constante."""
        return self.sigma
    
    def media_condicional(self, tempo: float) -> float:
        """
        Calcula E[P(t) | P(0) = P₀].
        
        E[P(t)] = μ + (P₀ - μ)*exp(-θt)
        """
        return self.mu + (self.P0 - self.mu) * np.exp(-self.theta * tempo)
    
    def variancia_condicional(self, tempo: float) -> float:
        """
        Calcula Var[P(t) | P(0) = P₀].
        
        Var[P(t)] = (σ²/2θ)*(1 - exp(-2θt))
        """
        termo = 1 - np.exp(-2 * self.theta * tempo)
        return (self.sigma**2 / (2 * self.theta)) * termo
    
    def variancia_estacionaria(self) -> float:
        """Variância no estado estacionário: σ²/(2θ)."""
        return self.sigma**2 / (2 * self.theta)
    
    def tempo_correlacao(self) -> float:
        """Tempo de correlação (half-life): ln(2)/θ."""
        return np.log(2) / self.theta
    
    def euler_maruyama_passo(
        self,
        populacao: float,
        tempo: float,
        dt: float,
        dW: float
    ) -> float:
        """
        Passo de Euler-Maruyama para OU.
        """
        mu = self.drift(populacao)
        sig = self.difusao()
        
        nova_populacao = populacao + mu * dt + sig * dW
        return nova_populacao  # OU pode ser negativo em teoria, mas para população talvez não

    def milstein_passo(
        self,
        populacao: float,
        tempo: float,
        dt: float,
        dW: float
    ) -> float:
        """
        Passo de Milstein para OU (igual a Euler pois difusão é constante).
        """
        return self.euler_maruyama_passo(populacao, tempo, dt, dW)

    def simular_exato(
        self,
        vetor_tempo: np.ndarray,
        rng: np.random.Generator
    ) -> np.ndarray:
        """
        Simulação exata do processo OU.
        
        Usa a solução analítica da distribuição condicional.
        
        Args:
            vetor_tempo: Array de tempos
            rng: Gerador de números aleatórios
            
        Returns:
            Array de populações
        """
        n = len(vetor_tempo)
        P = np.zeros(n)
        P[0] = self.P0
        
        for i in range(1, n):
            dt = vetor_tempo[i] - vetor_tempo[i-1]
            
            # Média e variância condicionais
            exp_theta_dt = np.exp(-self.theta * dt)
            media = self.mu + (P[i-1] - self.mu) * exp_theta_dt
            var = (self.sigma**2 / (2 * self.theta)) * (1 - exp_theta_dt**2)
            
            # Amostra da distribuição normal
            P[i] = rng.normal(media, np.sqrt(var))
        
        return np.maximum(P, 0)  # Garantir não-negatividade


class SDEComSaltosPoisson:
    """
    SDE com Saltos de Poisson (Jump-Diffusion)
    ===========================================
    
    Equação:
    
    dP(t) = μ(P)*dt + σ(P)*dW(t) + γ*P(t⁻)*dN(t)
    
    Onde:
        - N(t): processo de Poisson com intensidade λ
        - γ: tamanho relativo do salto (pode ser aleatório)
        - P(t⁻): valor imediatamente antes do salto
        
    Modelo de Merton para populações: saltos representam
    eventos discretos como epidemias ou imigração em massa.
    """
    
    def __init__(
        self,
        taxa_crescimento: float = 0.03,
        capacidade_suporte: float = 100000.0,
        volatilidade: float = 0.05,
        intensidade_saltos: float = 0.2,
        media_salto: float = -0.05,
        desvio_salto: float = 0.02,
        populacao_inicial: float = 1000.0
    ):
        """
        Inicializa a SDE com saltos.
        
        Args:
            taxa_crescimento: r - taxa de crescimento
            capacidade_suporte: K - capacidade máxima
            volatilidade: σ - volatilidade difusiva
            intensidade_saltos: λ - taxa de chegada de saltos
            media_salto: μ_J - média do tamanho do salto
            desvio_salto: σ_J - desvio padrão do salto
            populacao_inicial: P₀
        """
        self.r = taxa_crescimento
        self.K = capacidade_suporte
        self.sigma = volatilidade
        self.lambda_salto = intensidade_saltos
        self.mu_salto = media_salto
        self.sigma_salto = desvio_salto
        self.P0 = populacao_inicial
        
        self.nome = "SDE Jump-Diffusion (Merton)"
        self.rng = np.random.default_rng()  # RNG interno padrão
    
    def set_rng(self, rng: np.random.Generator):
        """Define o gerador de números aleatórios."""
        self.rng = rng
    
    def drift(self, populacao: float) -> float:
        """Drift logístico."""
        return self.r * populacao * (1 - populacao / self.K)
    
    def difusao(self, populacao: float) -> float:
        """Difusão geométrica."""
        return self.sigma * populacao
    
    def gerar_tamanho_salto(self, rng: np.random.Generator) -> float:
        """
        Gera tamanho do salto (log-normal).
        
        J = exp(μ_J + σ_J * Z) - 1, onde Z ~ N(0,1)
        """
        Z = rng.normal()
        return np.exp(self.mu_salto + self.sigma_salto * Z) - 1
    
    def simular_passo(
        self,
        populacao: float,
        dt: float,
        rng: np.random.Generator
    ) -> Tuple[float, int]:
        """
        Simula um passo da SDE com saltos.
        
        Args:
            populacao: População atual
            dt: Passo de tempo
            rng: Gerador aleatório
            
        Returns:
            (nova_populacao, numero_saltos)
        """
        # Parte difusiva
        dW = rng.normal(0, np.sqrt(dt))
        mu = self.drift(populacao)
        sig = self.difusao(populacao)
        
        # Número de saltos (Poisson)
        n_saltos = rng.poisson(self.lambda_salto * dt)
        
        # Componente de salto
        salto_total = 0.0
        for _ in range(n_saltos):
            J = self.gerar_tamanho_salto(rng)
            salto_total += J * populacao
        
        # Atualização
        nova_pop = populacao + mu * dt + sig * dW + salto_total
        
        return max(0.0, nova_pop), n_saltos
    
    def compensador_saltos(self) -> float:
        """
        Calcula E[J] para drift ajustado.
        
        Para J log-normal: E[exp(μ_J + σ_J*Z)] = exp(μ_J + σ_J²/2)
        """
        return np.exp(self.mu_salto + 0.5 * self.sigma_salto**2) - 1

    def euler_maruyama_passo(
        self,
        populacao: float,
        tempo: float,
        dt: float,
        dW: float
    ) -> float:
        """
        Passo de Euler-Maruyama com saltos.
        
        Usa dW fornecido para a parte difusiva e self.rng para os saltos.
        """
        mu = self.drift(populacao)
        sig = self.difusao(populacao)
        
        # Número de saltos (Poisson)
        n_saltos = self.rng.poisson(self.lambda_salto * dt)
        
        # Componente de salto
        salto_total = 0.0
        for _ in range(n_saltos):
            J = self.gerar_tamanho_salto(self.rng)
            salto_total += J * populacao
        
        nova_pop = populacao + mu * dt + sig * dW + salto_total
        
        return max(0.0, nova_pop)

    def milstein_passo(
        self,
        populacao: float,
        tempo: float,
        dt: float,
        dW: float
    ) -> float:
        """Milstein com saltos (simplificado)."""
        return self.euler_maruyama_passo(populacao, tempo, dt, dW)


class SDERuidoColorido:
    """
    SDE com Ruído Colorido (Correlacionado)
    ========================================
    
    Sistema de equações:
    
    dP/dt = μ(P) + σ*ξ(t)
    dξ/dt = -ξ/τ + (1/τ)*η(t)
    
    Onde:
        - ξ(t): ruído colorido (processo OU)
        - η(t): ruído branco
        - τ: tempo de correlação do ruído
        
    O ruído colorido tem função de autocorrelação:
    ⟨ξ(t)ξ(s)⟩ = (D/τ)*exp(-|t-s|/τ)
    
    Mais realista que ruído branco para flutuações ambientais.
    """
    
    def __init__(
        self,
        taxa_crescimento: float = 0.03,
        capacidade_suporte: float = 100000.0,
        intensidade_ruido: float = 0.05,
        tempo_correlacao: float = 5.0,
        populacao_inicial: float = 1000.0
    ):
        """
        Inicializa a SDE com ruído colorido.
        
        Args:
            taxa_crescimento: r - taxa de crescimento
            capacidade_suporte: K - capacidade de suporte
            intensidade_ruido: σ - intensidade do ruído
            tempo_correlacao: τ - escala temporal de correlação
            populacao_inicial: P₀
        """
        self.r = taxa_crescimento
        self.K = capacidade_suporte
        self.sigma = intensidade_ruido
        self.tau = tempo_correlacao
        self.P0 = populacao_inicial
        
        # Estado do ruído colorido
        self.xi = 0.0
        
        self.nome = "SDE com Ruído Colorido"
    
    def drift_populacao(self, populacao: float, ruido: float) -> float:
        """
        Drift da população incluindo ruído colorido.
        
        dP/dt = r*P*(1 - P/K) + σ*P*ξ
        """
        crescimento = self.r * populacao * (1 - populacao / self.K)
        flutuacao = self.sigma * populacao * ruido
        return crescimento + flutuacao
    
    def drift_ruido(self, ruido: float) -> float:
        """
        Drift do ruído colorido (reversão à média).
        
        dξ/dt = -ξ/τ
        """
        return -ruido / self.tau
    
    def simular_passo_sistema(
        self,
        populacao: float,
        ruido: float,
        dt: float,
        rng: np.random.Generator
    ) -> Tuple[float, float]:
        """
        Simula um passo do sistema acoplado.
        
        Args:
            populacao: População atual
            ruido: Estado do ruído colorido
            dt: Passo de tempo
            rng: Gerador aleatório
            
        Returns:
            (nova_populacao, novo_ruido)
        """
        # Atualizar ruído colorido
        dW = rng.normal(0, np.sqrt(dt))
        termo_reversao = -ruido / self.tau * dt
        termo_estocastico = np.sqrt(2 / self.tau) * dW
        novo_ruido = ruido + termo_reversao + termo_estocastico
        
        # Atualizar população
        dP = self.drift_populacao(populacao, ruido) * dt
        nova_pop = populacao + dP
        
        return max(0.0, nova_pop), novo_ruido
    
    def densidade_espectral_ruido(self, omega: float) -> float:
        """
        Densidade espectral do ruído colorido.
        
        S(ω) = 2D*τ / (1 + ω²τ²)
        
        Ruído branco: S(ω) = constante
        Ruído colorido: S(ω) → 0 para ω → ∞
        """
        tau = self.tau
        D = 1.0  # Intensidade normalizada
        return 2 * D * tau / (1 + (omega * tau)**2)

    def euler_maruyama_passo(
        self,
        populacao: float,
        tempo: float,
        dt: float,
        dW: float
    ) -> float:
        """
        Passo de Euler-Maruyama adaptado para sistema acoplado.
        Mantém o estado do ruído internamente.
        """
        # Atualizar ruído colorido
        # Nota: dW aqui é usado para o ruído colorido
        termo_reversao = -self.xi / self.tau * dt
        termo_estocastico = np.sqrt(2 / self.tau) * dW
        self.xi = self.xi + termo_reversao + termo_estocastico
        
        # Atualizar população
        dP = self.drift_populacao(populacao, self.xi) * dt
        nova_pop = populacao + dP
        
        return max(0.0, nova_pop)

    def milstein_passo(
        self,
        populacao: float,
        tempo: float,
        dt: float,
        dW: float
    ) -> float:
        """
        Milstein para ruído colorido (simplificado como Euler por enquanto).
        """
        return self.euler_maruyama_passo(populacao, tempo, dt, dW)


class SDEItoStratonovich:
    """
    Comparação entre Interpretações de Itô e Stratonovich
    =======================================================
    
    Mesma SDE formal pode ter duas interpretações:
    
    Itô:
        dP = μ_I*dt + σ*dW
        
    Stratonovich:
        dP = μ_S*dt + σ ∘ dW
        
    Relação:
        μ_I = μ_S - (1/2)*σ*(∂σ/∂P)
        
    Stratonovich respeita regras usuais de cálculo;
    Itô é mais conveniente para simulação e análise.
    """
    
    def __init__(
        self,
        taxa_crescimento: float = 0.03,
        volatilidade: float = 0.1,
        populacao_inicial: float = 1000.0
    ):
        """
        Inicializa para comparação Itô vs Stratonovich.
        
        Args:
            taxa_crescimento: r
            volatilidade: σ
            populacao_inicial: P₀
        """
        self.r = taxa_crescimento
        self.sigma = volatilidade
        self.P0 = populacao_inicial
        
        self.nome = "Comparação Itô-Stratonovich"
    
    def drift_stratonovich(self, populacao: float) -> float:
        """Drift na interpretação de Stratonovich."""
        return self.r * populacao
    
    def drift_ito(self, populacao: float) -> float:
        """
        Drift na interpretação de Itô.
        
        μ_I = μ_S - (1/2)*σ*σ' = r*P - (1/2)*σ*P*σ = (r - σ²/2)*P
        """
        correcao_ito = 0.5 * self.sigma**2
        return (self.r - correcao_ito) * populacao
    
    def difusao(self, populacao: float) -> float:
        """Difusão geométrica (igual nas duas interpretações)."""
        return self.sigma * populacao
    
    def solucao_analitica_stratonovich(
        self,
        vetor_tempo: np.ndarray,
        W: np.ndarray
    ) -> np.ndarray:
        """
        Solução exata para Stratonovich (Movimento Browniano Geométrico).
        
        P(t) = P₀ * exp(r*t + σ*W(t))
        """
        return self.P0 * np.exp(self.r * vetor_tempo + self.sigma * W)
    
    def solucao_analitica_ito(
        self,
        vetor_tempo: np.ndarray,
        W: np.ndarray
    ) -> np.ndarray:
        """
        Solução exata para Itô.
        
        P(t) = P₀ * exp((r - σ²/2)*t + σ*W(t))
        """
        drift_efetivo = self.r - 0.5 * self.sigma**2
        return self.P0 * np.exp(drift_efetivo * vetor_tempo + self.sigma * W)
    
    def converter_ito_para_stratonovich(
        self,
        drift_ito: Callable,
        difusao: Callable
    ) -> Callable:
        """
        Converte drift de Itô para Stratonovich.
        
        μ_S = μ_I + (1/2)*σ*(∂σ/∂P)
        """
        def drift_stratonovich(P, t):
            # Aproximação numérica da derivada
            h = P * 1e-8
            dsigma = (difusao(P + h, t) - difusao(P - h, t)) / (2 * h)
            correcao = 0.5 * difusao(P, t) * dsigma
            return drift_ito(P, t) + correcao
        
        return drift_stratonovich


class SimuladorSDE:
    """
    Simulador unificado para SDEs populacionais.
    """
    
    def __init__(
        self,
        modelo: object,
        metodo: str = 'euler_maruyama',
        semente: int = 42
    ):
        """
        Inicializa o simulador.
        
        Args:
            modelo: Instância de um modelo SDE
            metodo: 'euler_maruyama', 'milstein', 'heun'
            semente: Semente para reprodutibilidade
        """
        self.modelo = modelo
        self.metodo = metodo
        self.rng = np.random.default_rng(semente)
        
        # Compartilhar RNG com o modelo se possível
        if hasattr(self.modelo, 'set_rng'):
            self.modelo.set_rng(self.rng)
        elif hasattr(self.modelo, 'rng'):
            self.modelo.rng = self.rng
    
    def simular(
        self,
        tempo_final: float,
        dt: float,
        n_simulacoes: int = 1000
    ) -> ResultadoSDE:
        """
        Executa simulações Monte Carlo.
        
        Args:
            tempo_final: Tempo final da simulação
            dt: Passo de tempo
            n_simulacoes: Número de trajetórias
            
        Returns:
            ResultadoSDE com estatísticas
        """
        n_passos = int(tempo_final / dt)
        tempo = np.linspace(0, tempo_final, n_passos + 1)
        
        trajetorias = np.zeros((n_simulacoes, n_passos + 1))
        
        for i in range(n_simulacoes):
            trajetorias[i, :] = self._simular_trajetoria(tempo, dt)
        
        # Estatísticas
        media = np.mean(trajetorias, axis=0)
        variancia = np.var(trajetorias, axis=0)
        
        percentis = {
            5: np.percentile(trajetorias, 5, axis=0),
            25: np.percentile(trajetorias, 25, axis=0),
            50: np.percentile(trajetorias, 50, axis=0),
            75: np.percentile(trajetorias, 75, axis=0),
            95: np.percentile(trajetorias, 95, axis=0)
        }
        
        return ResultadoSDE(
            tempo=tempo,
            trajetorias=trajetorias,
            media=media,
            variancia=variancia,
            percentis=percentis,
            parametros={'dt': dt, 'n_simulacoes': n_simulacoes}
        )
    
    def _simular_trajetoria(
        self,
        tempo: np.ndarray,
        dt: float
    ) -> np.ndarray:
        """Simula uma trajetória individual."""
        
        # Verificar se o modelo tem simulação exata e se o método não foi forçado
        if hasattr(self.modelo, 'simular_exato') and self.metodo == 'exato':
            return self.modelo.simular_exato(tempo, self.rng)

        n = len(tempo)
        P = np.zeros(n)
        P[0] = self.modelo.P0
        
        # Resetar estado interno se necessário (para ruído colorido)
        if hasattr(self.modelo, 'xi'):
            self.modelo.xi = 0.0
        
        for i in range(1, n):
            dW = self.rng.normal(0, np.sqrt(dt))
            
            if self.metodo == 'euler_maruyama':
                P[i] = self.modelo.euler_maruyama_passo(
                    P[i-1], tempo[i-1], dt, dW
                )
            elif self.metodo == 'milstein':
                P[i] = self.modelo.milstein_passo(
                    P[i-1], tempo[i-1], dt, dW
                )
            else:
                # Tentar usar exato como fallback se disponível
                if hasattr(self.modelo, 'simular_exato'):
                     return self.modelo.simular_exato(tempo, self.rng)
                raise ValueError(f"Método desconhecido: {self.metodo}")
        
        return P
