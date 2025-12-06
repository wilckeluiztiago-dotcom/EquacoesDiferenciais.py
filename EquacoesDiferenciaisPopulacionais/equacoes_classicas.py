"""
Módulo de Equações Diferenciais Clássicas
==========================================

Implementação de modelos clássicos de crescimento populacional:
- Modelo Malthusiano (exponencial)
- Modelo Logístico de Verhulst
- Modelo de Gompertz
- Modelo com Efeito Allee
- Modelo de Lotka-Volterra (predador-presa)

Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Callable, Tuple, Optional
from dataclasses import dataclass


@dataclass
class SolucaoAnalitica:
    """Container para soluções analíticas quando disponíveis."""
    tempo: np.ndarray
    populacao: np.ndarray
    nome_modelo: str
    parametros: dict


class ModeloMalthusiano:
    """
    Modelo de crescimento exponencial de Malthus.
    
    Equação: dP/dt = r * P
    
    Onde:
        P: população
        r: taxa intrínseca de crescimento
        
    Solução analítica: P(t) = P₀ * exp(r*t)
    """
    
    def __init__(self, taxa_crescimento: float = 0.03, populacao_inicial: float = 1000.0):
        """
        Inicializa o modelo Malthusiano.
        
        Args:
            taxa_crescimento: Taxa intrínseca de crescimento (r)
            populacao_inicial: População inicial (P₀)
        """
        self.taxa_crescimento = taxa_crescimento
        self.populacao_inicial = populacao_inicial
        self.nome = "Modelo Malthusiano (Exponencial)"
    
    def derivada(self, tempo: float, populacao: float) -> float:
        """
        Calcula dP/dt para o modelo Malthusiano.
        
        Args:
            tempo: Tempo atual (não usado, modelo autônomo)
            populacao: População atual
            
        Returns:
            Taxa de variação da população
        """
        return self.taxa_crescimento * populacao
    
    def funcao_vetorial(self) -> Callable:
        """Retorna função compatível com scipy.integrate."""
        def f(t, y):
            return self.taxa_crescimento * y
        return f
    
    def solucao_analitica(self, vetor_tempo: np.ndarray) -> SolucaoAnalitica:
        """
        Calcula solução analítica exata.
        
        Args:
            vetor_tempo: Array de tempos
            
        Returns:
            SolucaoAnalitica com população em cada tempo
        """
        populacao = self.populacao_inicial * np.exp(self.taxa_crescimento * vetor_tempo)
        
        return SolucaoAnalitica(
            tempo=vetor_tempo,
            populacao=populacao,
            nome_modelo=self.nome,
            parametros={
                'r': self.taxa_crescimento,
                'P0': self.populacao_inicial
            }
        )
    
    def tempo_duplicacao(self) -> float:
        """Calcula tempo de duplicação da população."""
        if self.taxa_crescimento <= 0:
            return float('inf')
        return np.log(2) / self.taxa_crescimento


class ModeloLogistico:
    """
    Modelo logístico de Verhulst.
    
    Equação: dP/dt = r * P * (1 - P/K)
    
    Onde:
        P: população
        r: taxa intrínseca de crescimento
        K: capacidade de suporte do ambiente
        
    Solução analítica: P(t) = K / (1 + ((K - P₀)/P₀) * exp(-r*t))
    """
    
    def __init__(
        self, 
        taxa_crescimento: float = 0.03,
        capacidade_suporte: float = 100000.0,
        populacao_inicial: float = 1000.0
    ):
        """
        Inicializa o modelo Logístico.
        
        Args:
            taxa_crescimento: Taxa intrínseca de crescimento (r)
            capacidade_suporte: Capacidade de suporte (K)
            populacao_inicial: População inicial (P₀)
        """
        self.taxa_crescimento = taxa_crescimento
        self.capacidade_suporte = capacidade_suporte
        self.populacao_inicial = populacao_inicial
        self.nome = "Modelo Logístico de Verhulst"
    
    def derivada(self, tempo: float, populacao: float) -> float:
        """
        Calcula dP/dt para o modelo Logístico.
        
        Args:
            tempo: Tempo atual
            populacao: População atual
            
        Returns:
            Taxa de variação da população
        """
        return self.taxa_crescimento * populacao * (1 - populacao / self.capacidade_suporte)
    
    def funcao_vetorial(self) -> Callable:
        """Retorna função compatível com scipy.integrate."""
        r = self.taxa_crescimento
        K = self.capacidade_suporte
        
        def f(t, y):
            return r * y * (1 - y / K)
        return f
    
    def solucao_analitica(self, vetor_tempo: np.ndarray) -> SolucaoAnalitica:
        """
        Calcula solução analítica exata.
        
        Args:
            vetor_tempo: Array de tempos
            
        Returns:
            SolucaoAnalitica com população em cada tempo
        """
        P0 = self.populacao_inicial
        K = self.capacidade_suporte
        r = self.taxa_crescimento
        
        # Evita divisão por zero
        if P0 == 0:
            populacao = np.zeros_like(vetor_tempo)
        else:
            constante = (K - P0) / P0
            populacao = K / (1 + constante * np.exp(-r * vetor_tempo))
        
        return SolucaoAnalitica(
            tempo=vetor_tempo,
            populacao=populacao,
            nome_modelo=self.nome,
            parametros={
                'r': self.taxa_crescimento,
                'K': self.capacidade_suporte,
                'P0': self.populacao_inicial
            }
        )
    
    def ponto_inflexao(self) -> Tuple[float, float]:
        """
        Calcula o ponto de inflexão (crescimento máximo).
        
        Returns:
            (tempo, população) no ponto de inflexão
        """
        P0 = self.populacao_inicial
        K = self.capacidade_suporte
        r = self.taxa_crescimento
        
        # População no ponto de inflexão é K/2
        P_inflexao = K / 2
        
        # Tempo no ponto de inflexão
        if P0 > 0 and P0 != K:
            t_inflexao = (1 / r) * np.log((K - P0) / P0)
        else:
            t_inflexao = 0.0
            
        return t_inflexao, P_inflexao
    
    def taxa_crescimento_maxima(self) -> float:
        """Calcula taxa de crescimento máxima (em P = K/2)."""
        return self.taxa_crescimento * self.capacidade_suporte / 4


class ModeloGompertz:
    """
    Modelo de crescimento de Gompertz.
    
    Equação: dP/dt = r * P * ln(K/P)
    
    Usado frequentemente para modelar crescimento de tumores e populações
    com crescimento assintótico lento.
    
    Solução analítica: P(t) = K * exp(ln(P₀/K) * exp(-r*t))
    """
    
    def __init__(
        self,
        taxa_crescimento: float = 0.03,
        capacidade_suporte: float = 100000.0,
        populacao_inicial: float = 1000.0
    ):
        """
        Inicializa o modelo de Gompertz.
        
        Args:
            taxa_crescimento: Taxa de crescimento (r)
            capacidade_suporte: Capacidade de suporte (K)
            populacao_inicial: População inicial (P₀)
        """
        self.taxa_crescimento = taxa_crescimento
        self.capacidade_suporte = capacidade_suporte
        self.populacao_inicial = populacao_inicial
        self.nome = "Modelo de Gompertz"
    
    def derivada(self, tempo: float, populacao: float) -> float:
        """
        Calcula dP/dt para o modelo de Gompertz.
        
        Args:
            tempo: Tempo atual
            populacao: População atual
            
        Returns:
            Taxa de variação da população
        """
        if populacao <= 0:
            return 0.0
        return self.taxa_crescimento * populacao * np.log(self.capacidade_suporte / populacao)
    
    def funcao_vetorial(self) -> Callable:
        """Retorna função compatível com scipy.integrate."""
        r = self.taxa_crescimento
        K = self.capacidade_suporte
        
        def f(t, y):
            if y <= 0:
                return 0.0
            return r * y * np.log(K / y)
        return f
    
    def solucao_analitica(self, vetor_tempo: np.ndarray) -> SolucaoAnalitica:
        """
        Calcula solução analítica exata.
        
        Args:
            vetor_tempo: Array de tempos
            
        Returns:
            SolucaoAnalitica com população em cada tempo
        """
        P0 = self.populacao_inicial
        K = self.capacidade_suporte
        r = self.taxa_crescimento
        
        # P(t) = K * exp(ln(P0/K) * exp(-r*t))
        log_razao = np.log(P0 / K)
        populacao = K * np.exp(log_razao * np.exp(-r * vetor_tempo))
        
        return SolucaoAnalitica(
            tempo=vetor_tempo,
            populacao=populacao,
            nome_modelo=self.nome,
            parametros={
                'r': self.taxa_crescimento,
                'K': self.capacidade_suporte,
                'P0': self.populacao_inicial
            }
        )
    
    def ponto_inflexao(self) -> Tuple[float, float]:
        """
        Calcula o ponto de inflexão.
        
        Returns:
            (tempo, população) no ponto de inflexão
        """
        P0 = self.populacao_inicial
        K = self.capacidade_suporte
        r = self.taxa_crescimento
        
        # População no ponto de inflexão é K/e
        P_inflexao = K / np.e
        
        # Tempo calculado a partir da solução analítica
        if P0 > 0:
            t_inflexao = -(1 / r) * np.log(-1 / np.log(P0 / K))
        else:
            t_inflexao = 0.0
            
        return t_inflexao, P_inflexao


class ModeloAllee:
    """
    Modelo com efeito Allee (depensação).
    
    Equação: dP/dt = r * P * (P/A - 1) * (1 - P/K)
    
    Onde:
        A: limiar de Allee (população mínima viável)
        K: capacidade de suporte
        r: taxa de crescimento
        
    O efeito Allee modela a dificuldade de crescimento em baixas densidades.
    """
    
    def __init__(
        self,
        taxa_crescimento: float = 0.03,
        capacidade_suporte: float = 100000.0,
        limiar_allee: float = 100.0,
        populacao_inicial: float = 1000.0
    ):
        """
        Inicializa o modelo com efeito Allee.
        
        Args:
            taxa_crescimento: Taxa de crescimento (r)
            capacidade_suporte: Capacidade de suporte (K)
            limiar_allee: Limiar de Allee (A)
            populacao_inicial: População inicial (P₀)
        """
        self.taxa_crescimento = taxa_crescimento
        self.capacidade_suporte = capacidade_suporte
        self.limiar_allee = limiar_allee
        self.populacao_inicial = populacao_inicial
        self.nome = "Modelo com Efeito Allee"
        
        # Validação
        if limiar_allee >= capacidade_suporte:
            raise ValueError("Limiar de Allee deve ser menor que capacidade de suporte")
    
    def derivada(self, tempo: float, populacao: float) -> float:
        """
        Calcula dP/dt para o modelo com efeito Allee.
        
        Args:
            tempo: Tempo atual
            populacao: População atual
            
        Returns:
            Taxa de variação da população
        """
        r = self.taxa_crescimento
        K = self.capacidade_suporte
        A = self.limiar_allee
        
        termo_allee = (populacao / A) - 1
        termo_logistico = 1 - populacao / K
        
        return r * populacao * termo_allee * termo_logistico
    
    def funcao_vetorial(self) -> Callable:
        """Retorna função compatível com scipy.integrate."""
        r = self.taxa_crescimento
        K = self.capacidade_suporte
        A = self.limiar_allee
        
        def f(t, y):
            return r * y * ((y / A) - 1) * (1 - y / K)
        return f
    
    def pontos_equilibrio(self) -> Tuple[float, float, float]:
        """
        Retorna os pontos de equilíbrio do sistema.
        
        Returns:
            (0, A, K) - os três pontos de equilíbrio
        """
        return 0.0, self.limiar_allee, self.capacidade_suporte
    
    def estabilidade_equilibrios(self) -> dict:
        """
        Analisa a estabilidade dos pontos de equilíbrio.
        
        Returns:
            Dicionário com análise de estabilidade
        """
        return {
            'P = 0': 'Estável (atrator)',
            f'P = A = {self.limiar_allee}': 'Instável (repulsor)',
            f'P = K = {self.capacidade_suporte}': 'Estável (atrator)'
        }


class ModeloLotkaVolterra:
    """
    Modelo de Lotka-Volterra (predador-presa).
    
    Equações:
        dP/dt = α*P - β*P*Q       (presa)
        dQ/dt = δ*P*Q - γ*Q       (predador)
    
    Onde:
        P: população de presas
        Q: população de predadores
        α: taxa de crescimento das presas
        β: taxa de predação
        γ: taxa de mortalidade dos predadores
        δ: eficiência de conversão de presas em predadores
    """
    
    def __init__(
        self,
        taxa_crescimento_presa: float = 0.1,
        taxa_predacao: float = 0.02,
        taxa_mortalidade_predador: float = 0.3,
        eficiencia_conversao: float = 0.01,
        populacao_inicial_presa: float = 100.0,
        populacao_inicial_predador: float = 10.0
    ):
        """
        Inicializa o modelo de Lotka-Volterra.
        
        Args:
            taxa_crescimento_presa: α - crescimento das presas
            taxa_predacao: β - taxa de predação
            taxa_mortalidade_predador: γ - mortalidade dos predadores
            eficiencia_conversao: δ - conversão de presas em predadores
            populacao_inicial_presa: P₀
            populacao_inicial_predador: Q₀
        """
        self.alpha = taxa_crescimento_presa
        self.beta = taxa_predacao
        self.gamma = taxa_mortalidade_predador
        self.delta = eficiencia_conversao
        self.P0 = populacao_inicial_presa
        self.Q0 = populacao_inicial_predador
        self.nome = "Modelo de Lotka-Volterra (Predador-Presa)"
    
    def derivada(self, tempo: float, estado: np.ndarray) -> np.ndarray:
        """
        Calcula o sistema de derivadas.
        
        Args:
            tempo: Tempo atual
            estado: [P, Q] - populações atuais
            
        Returns:
            [dP/dt, dQ/dt]
        """
        P, Q = estado
        
        dP_dt = self.alpha * P - self.beta * P * Q
        dQ_dt = self.delta * P * Q - self.gamma * Q
        
        return np.array([dP_dt, dQ_dt])
    
    def funcao_vetorial(self) -> Callable:
        """Retorna função compatível com scipy.integrate."""
        alpha = self.alpha
        beta = self.beta
        gamma = self.gamma
        delta = self.delta
        
        def f(t, y):
            P, Q = y
            dP = alpha * P - beta * P * Q
            dQ = delta * P * Q - gamma * Q
            return [dP, dQ]
        return f
    
    def ponto_equilibrio_nao_trivial(self) -> Tuple[float, float]:
        """
        Calcula o ponto de equilíbrio não trivial.
        
        Returns:
            (P*, Q*) no equilíbrio
        """
        P_eq = self.gamma / self.delta
        Q_eq = self.alpha / self.beta
        return P_eq, Q_eq
    
    def periodo_oscilacao(self) -> float:
        """
        Calcula o período aproximado das oscilações.
        
        Returns:
            Período aproximado
        """
        # Linearização em torno do equilíbrio
        omega = np.sqrt(self.alpha * self.gamma)
        return 2 * np.pi / omega
    
    def invariante_lotka_volterra(self, P: float, Q: float) -> float:
        """
        Calcula o invariante de Lotka-Volterra (integral primeira).
        
        H = δP - γln(P) + βQ - αln(Q)
        
        Args:
            P: População de presas
            Q: População de predadores
            
        Returns:
            Valor do invariante
        """
        if P <= 0 or Q <= 0:
            return float('inf')
        
        return (self.delta * P - self.gamma * np.log(P) + 
                self.beta * Q - self.alpha * np.log(Q))


class ModeloLogisticoGeneralizado:
    """
    Modelo logístico generalizado (theta-logístico).
    
    Equação: dP/dt = r * P * (1 - (P/K)^θ)
    
    Onde θ controla a forma da curva de crescimento:
        θ = 1: logístico padrão
        θ < 1: crescimento mais rápido em densidades baixas
        θ > 1: crescimento mais lento em densidades baixas
    """
    
    def __init__(
        self,
        taxa_crescimento: float = 0.03,
        capacidade_suporte: float = 100000.0,
        theta: float = 1.0,
        populacao_inicial: float = 1000.0
    ):
        """
        Inicializa o modelo logístico generalizado.
        
        Args:
            taxa_crescimento: Taxa de crescimento (r)
            capacidade_suporte: Capacidade de suporte (K)
            theta: Parâmetro de forma (θ)
            populacao_inicial: População inicial (P₀)
        """
        self.taxa_crescimento = taxa_crescimento
        self.capacidade_suporte = capacidade_suporte
        self.theta = theta
        self.populacao_inicial = populacao_inicial
        self.nome = f"Modelo Logístico Generalizado (θ = {theta})"
    
    def derivada(self, tempo: float, populacao: float) -> float:
        """
        Calcula dP/dt para o modelo logístico generalizado.
        
        Args:
            tempo: Tempo atual
            populacao: População atual
            
        Returns:
            Taxa de variação da população
        """
        r = self.taxa_crescimento
        K = self.capacidade_suporte
        theta = self.theta
        
        return r * populacao * (1 - (populacao / K) ** theta)
    
    def funcao_vetorial(self) -> Callable:
        """Retorna função compatível com scipy.integrate."""
        r = self.taxa_crescimento
        K = self.capacidade_suporte
        theta = self.theta
        
        def f(t, y):
            if y <= 0:
                return 0.0
            return r * y * (1 - (y / K) ** theta)
        return f


# =============================================================================
# FUNÇÕES AUXILIARES
# =============================================================================

def criar_modelo_classico(
    tipo: str,
    parametros: dict
) -> object:
    """
    Factory para criar modelos clássicos.
    
    Args:
        tipo: Tipo do modelo ('malthusiano', 'logistico', 'gompertz', 'allee')
        parametros: Dicionário de parâmetros
        
    Returns:
        Instância do modelo correspondente
    """
    modelos = {
        'malthusiano': ModeloMalthusiano,
        'logistico': ModeloLogistico,
        'gompertz': ModeloGompertz,
        'allee': ModeloAllee,
        'lotka_volterra': ModeloLotkaVolterra,
        'logistico_generalizado': ModeloLogisticoGeneralizado
    }
    
    if tipo.lower() not in modelos:
        raise ValueError(f"Modelo desconhecido: {tipo}. Opções: {list(modelos.keys())}")
    
    return modelos[tipo.lower()](**parametros)


def listar_modelos_disponiveis() -> list:
    """Retorna lista de modelos clássicos disponíveis."""
    return [
        'malthusiano',
        'logistico', 
        'gompertz',
        'allee',
        'lotka_volterra',
        'logistico_generalizado'
    ]
