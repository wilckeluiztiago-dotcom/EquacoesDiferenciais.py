"""
Módulo de Simulação Monte Carlo
================================

Simulações estocásticas para análise de modelos populacionais:
- Múltiplas trajetórias
- Análise de distribuições
- Tempos de primeira passagem
- Distribuição estacionária

Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Callable, Tuple, Optional, List, Dict
from dataclasses import dataclass
from scipy import stats


@dataclass
class ResultadoMonteCarlo:
    """Container para resultados de simulação Monte Carlo."""
    tempo: np.ndarray
    trajetorias: np.ndarray
    media: np.ndarray
    desvio_padrao: np.ndarray
    percentis: Dict[int, np.ndarray]
    n_simulacoes: int


@dataclass
class ResultadoPrimeiraPassagem:
    """Resultados de tempo de primeira passagem."""
    tempos: np.ndarray
    media: float
    desvio_padrao: float
    mediana: float
    distribuicao_kde: Optional[object]


class SimuladorMonteCarlo:
    """
    Simulador Monte Carlo para SDEs Populacionais
    ===============================================
    
    Executa múltiplas simulações estocásticas para:
    - Quantificar incerteza nas trajetórias
    - Calcular estatísticas de ensemble
    - Estimar distribuições de probabilidade
    """
    
    def __init__(
        self,
        drift: Callable,
        difusao: Callable,
        metodo: str = 'milstein',
        semente: int = 42
    ):
        """
        Inicializa simulador Monte Carlo.
        
        Args:
            drift: Função μ(t, P)
            difusao: Função σ(t, P)
            metodo: 'euler_maruyama' ou 'milstein'
            semente: Semente para reprodutibilidade
        """
        self.drift = drift
        self.difusao = difusao
        self.metodo = metodo
        self.rng = np.random.default_rng(semente)
    
    def simular_trajetoria(
        self,
        P0: float,
        tempo: np.ndarray,
        rng: np.random.Generator = None
    ) -> np.ndarray:
        """
        Simula uma trajetória individual.
        """
        if rng is None:
            rng = self.rng
        
        n = len(tempo)
        P = np.zeros(n)
        P[0] = P0
        
        for i in range(1, n):
            dt = tempo[i] - tempo[i-1]
            dW = rng.normal(0, np.sqrt(dt))
            
            t = tempo[i-1]
            p = P[i-1]
            
            mu = self.drift(t, p)
            sigma = self.difusao(t, p)
            
            if self.metodo == 'euler_maruyama':
                P[i] = p + mu * dt + sigma * dW
            
            elif self.metodo == 'milstein':
                # Aproximar derivada da difusão
                h = max(p * 1e-6, 1e-8)
                dsigma = (self.difusao(t, p + h) - self.difusao(t, p - h)) / (2 * h)
                
                P[i] = p + mu * dt + sigma * dW + 0.5 * sigma * dsigma * (dW**2 - dt)
            
            # Garantir não-negatividade
            P[i] = max(0, P[i])
        
        return P
    
    def simular_ensemble(
        self,
        P0: float,
        tempo_final: float,
        dt: float,
        n_simulacoes: int = 1000,
        percentis: List[int] = [5, 25, 50, 75, 95]
    ) -> ResultadoMonteCarlo:
        """
        Executa simulação Monte Carlo completa.
        
        Args:
            P0: População inicial
            tempo_final: Tempo final
            dt: Passo de tempo
            n_simulacoes: Número de trajetórias
            percentis: Percentis a calcular
            
        Returns:
            ResultadoMonteCarlo
        """
        tempo = np.arange(0, tempo_final + dt, dt)
        n_passos = len(tempo)
        
        trajetorias = np.zeros((n_simulacoes, n_passos))
        
        # Gerar sementes independentes para cada simulação
        seeds = self.rng.integers(0, 2**31, n_simulacoes)
        
        for i in range(n_simulacoes):
            rng_local = np.random.default_rng(seeds[i])
            trajetorias[i, :] = self.simular_trajetoria(P0, tempo, rng_local)
        
        # Estatísticas
        media = np.mean(trajetorias, axis=0)
        desvio = np.std(trajetorias, axis=0)
        
        percentis_calc = {
            p: np.percentile(trajetorias, p, axis=0)
            for p in percentis
        }
        
        return ResultadoMonteCarlo(
            tempo=tempo,
            trajetorias=trajetorias,
            media=media,
            desvio_padrao=desvio,
            percentis=percentis_calc,
            n_simulacoes=n_simulacoes
        )
    
    def calcular_distribuicao_tempo(
        self,
        trajetorias: np.ndarray,
        indice_tempo: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calcula distribuição empírica em um tempo fixo.
        
        Args:
            trajetorias: Array de trajetórias
            indice_tempo: Índice do tempo desejado
            
        Returns:
            (valores, densidade)
        """
        amostras = trajetorias[:, indice_tempo]
        
        # Remover outliers extremos
        q1, q3 = np.percentile(amostras, [1, 99])
        amostras_filtradas = amostras[(amostras >= q1) & (amostras <= q3)]
        
        # KDE
        kde = stats.gaussian_kde(amostras_filtradas)
        x = np.linspace(amostras_filtradas.min(), amostras_filtradas.max(), 200)
        
        return x, kde(x)
    
    def estimar_extincao(
        self,
        trajetorias: np.ndarray,
        limiar: float = 1.0
    ) -> float:
        """
        Estima probabilidade de extinção (P < limiar).
        
        Args:
            trajetorias: Array de trajetórias
            limiar: Limiar de extinção
            
        Returns:
            Probabilidade de extinção
        """
        # Verifica se algum momento cada trajetória cruza o limiar
        extincoes = np.any(trajetorias < limiar, axis=1)
        return np.mean(extincoes)


class AnalisePrimeiraPassagem:
    """
    Análise de Tempo de Primeira Passagem
    ======================================
    
    Calcula estatísticas do tempo para atingir um estado alvo.
    
    τ = inf{t > 0 : P(t) = P_alvo | P(0) = P0}
    """
    
    def __init__(self, simulador: SimuladorMonteCarlo):
        """
        Inicializa análise de primeira passagem.
        
        Args:
            simulador: Instância de SimuladorMonteCarlo
        """
        self.simulador = simulador
    
    def calcular_tempos(
        self,
        P0: float,
        P_alvo: float,
        tempo_max: float,
        dt: float,
        n_simulacoes: int = 1000,
        direcao: str = 'acima'
    ) -> ResultadoPrimeiraPassagem:
        """
        Calcula tempos de primeira passagem.
        
        Args:
            P0: População inicial
            P_alvo: População alvo
            tempo_max: Tempo máximo de simulação
            dt: Passo de tempo
            n_simulacoes: Número de simulações
            direcao: 'acima' ou 'abaixo' (cruzar de cima ou de baixo)
            
        Returns:
            ResultadoPrimeiraPassagem
        """
        tempo = np.arange(0, tempo_max + dt, dt)
        tempos_passagem = []
        
        for i in range(n_simulacoes):
            traj = self.simulador.simular_trajetoria(P0, tempo)
            
            # Encontrar primeiro cruzamento
            if direcao == 'acima':
                # Começando abaixo, cruzando para cima
                cruzamentos = np.where(traj >= P_alvo)[0]
            else:
                # Começando acima, cruzando para baixo
                cruzamentos = np.where(traj <= P_alvo)[0]
            
            if len(cruzamentos) > 0:
                idx = cruzamentos[0]
                tempos_passagem.append(tempo[idx])
        
        tempos = np.array(tempos_passagem)
        
        if len(tempos) > 0:
            kde = stats.gaussian_kde(tempos)
        else:
            kde = None
        
        return ResultadoPrimeiraPassagem(
            tempos=tempos,
            media=np.mean(tempos) if len(tempos) > 0 else np.inf,
            desvio_padrao=np.std(tempos) if len(tempos) > 0 else np.inf,
            mediana=np.median(tempos) if len(tempos) > 0 else np.inf,
            distribuicao_kde=kde
        )
    
    def probabilidade_atingir(
        self,
        P0: float,
        P_alvo: float,
        tempo_horizonte: float,
        dt: float,
        n_simulacoes: int = 1000
    ) -> float:
        """
        Calcula probabilidade de atingir P_alvo antes de tempo_horizonte.
        """
        resultado = self.calcular_tempos(
            P0, P_alvo, tempo_horizonte, dt, n_simulacoes
        )
        return len(resultado.tempos) / n_simulacoes


class DistribuicaoEstacionaria:
    """
    Análise da Distribuição Estacionária
    =====================================
    
    Para SDEs ergódicas, a distribuição converge para π(P).
    
    Método: time-averaging ou ensemble-averaging.
    """
    
    def __init__(self, simulador: SimuladorMonteCarlo):
        self.simulador = simulador
    
    def estimar_por_tempo(
        self,
        P0: float,
        tempo_total: float,
        tempo_burnin: float,
        dt: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estima distribuição estacionária por média temporal.
        
        Simula uma trajetória longa e usa a segunda metade.
        """
        tempo = np.arange(0, tempo_total + dt, dt)
        traj = self.simulador.simular_trajetoria(P0, tempo)
        
        # Descartar burn-in
        idx_burnin = int(tempo_burnin / dt)
        amostras = traj[idx_burnin:]
        
        # KDE
        kde = stats.gaussian_kde(amostras)
        x = np.linspace(amostras.min(), amostras.max(), 200)
        
        return x, kde(x)
    
    def estimar_por_ensemble(
        self,
        P0: float,
        tempo_final: float,
        dt: float,
        n_simulacoes: int = 1000
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estima distribuição estacionária por média de ensemble.
        
        Simula muitas trajetórias e usa o estado final.
        """
        tempo = np.arange(0, tempo_final + dt, dt)
        estados_finais = []
        
        for _ in range(n_simulacoes):
            traj = self.simulador.simular_trajetoria(P0, tempo)
            estados_finais.append(traj[-1])
        
        amostras = np.array(estados_finais)
        
        # Remover outliers
        q1, q3 = np.percentile(amostras, [1, 99])
        amostras_filtradas = amostras[(amostras >= q1) & (amostras <= q3)]
        
        kde = stats.gaussian_kde(amostras_filtradas)
        x = np.linspace(amostras_filtradas.min(), amostras_filtradas.max(), 200)
        
        return x, kde(x)
    
    def comparar_com_analitica(
        self,
        distribuicao_analitica: Callable,
        x: np.ndarray,
        densidade_numerica: np.ndarray
    ) -> Dict[str, float]:
        """
        Compara distribuição numérica com analítica.
        
        Returns:
            Métricas de comparação
        """
        densidade_analitica = distribuicao_analitica(x)
        
        # Normalizar
        dx = x[1] - x[0]
        densidade_analitica = densidade_analitica / (np.sum(densidade_analitica) * dx)
        densidade_numerica = densidade_numerica / (np.sum(densidade_numerica) * dx)
        
        # KL divergence
        with np.errstate(divide='ignore', invalid='ignore'):
            kl = np.sum(np.where(
                (densidade_numerica > 0) & (densidade_analitica > 0),
                densidade_numerica * np.log(densidade_numerica / densidade_analitica),
                0
            )) * dx
        
        # L2 error
        l2 = np.sqrt(np.sum((densidade_numerica - densidade_analitica)**2) * dx)
        
        # TV distance
        tv = 0.5 * np.sum(np.abs(densidade_numerica - densidade_analitica)) * dx
        
        return {
            'kl_divergence': kl,
            'l2_error': l2,
            'total_variation': tv
        }


class SimuladorPopulacaoEstruturada:
    """
    Simulação de População Estruturada por Idade
    =============================================
    
    Modelo de Leslie com estocasticidade.
    """
    
    def __init__(
        self,
        taxas_fertilidade: np.ndarray,
        taxas_sobrevivencia: np.ndarray,
        volatilidade: float = 0.1,
        semente: int = 42
    ):
        """
        Inicializa simulador de Leslie estocástico.
        
        Args:
            taxas_fertilidade: Taxas de fertilidade por classe etária
            taxas_sobrevivencia: Taxas de sobrevivência por classe etária
            volatilidade: Intensidade do ruído
            semente: Semente aleatória
        """
        self.F = taxas_fertilidade
        self.P = taxas_sobrevivencia
        self.sigma = volatilidade
        self.rng = np.random.default_rng(semente)
        
        # Construir matriz de Leslie
        n = len(taxas_fertilidade)
        self.L = np.zeros((n, n))
        self.L[0, :] = taxas_fertilidade
        for i in range(n - 1):
            self.L[i + 1, i] = taxas_sobrevivencia[i]
    
    def simular(
        self,
        n0: np.ndarray,
        n_geracoes: int
    ) -> np.ndarray:
        """
        Simula dinâmica populacional estruturada.
        
        Args:
            n0: Vetor populacional inicial por classe etária
            n_geracoes: Número de gerações
            
        Returns:
            Histórico populacional (n_geracoes, n_classes)
        """
        n_classes = len(n0)
        historico = np.zeros((n_geracoes + 1, n_classes))
        historico[0, :] = n0
        
        n = n0.copy()
        
        for t in range(n_geracoes):
            # Matriz com ruído
            ruido = 1 + self.sigma * self.rng.normal(size=self.L.shape)
            L_estocastica = self.L * np.maximum(ruido, 0)
            
            # Projetar
            n = L_estocastica @ n
            n = np.maximum(n, 0)  # Garantir não-negatividade
            
            historico[t + 1, :] = n
        
        return historico
    
    def calcular_taxa_crescimento(
        self,
        n_simulacoes: int = 100,
        n_geracoes: int = 100,
        n0: np.ndarray = None
    ) -> Tuple[float, float]:
        """
        Estima taxa de crescimento estocástico.
        
        λ_s = lim (1/t) * log(N(t)/N(0))
        
        Returns:
            (média, desvio padrão) da taxa de crescimento
        """
        if n0 is None:
            n0 = np.ones(len(self.F)) * 100
        
        taxas = []
        
        for _ in range(n_simulacoes):
            hist = self.simular(n0, n_geracoes)
            N_total = np.sum(hist, axis=1)
            
            # Taxa de crescimento log
            if N_total[-1] > 0 and N_total[0] > 0:
                taxa = np.log(N_total[-1] / N_total[0]) / n_geracoes
                taxas.append(taxa)
        
        return np.mean(taxas), np.std(taxas)


# =============================================================================
# FUNÇÕES DE CONVENIÊNCIA
# =============================================================================

def simular_monte_carlo_logistico(
    r: float,
    K: float,
    sigma: float,
    P0: float,
    tempo_final: float,
    n_simulacoes: int = 1000,
    dt: float = 0.01
) -> ResultadoMonteCarlo:
    """
    Simula modelo logístico estocástico.
    
    dP = r*P*(1 - P/K)*dt + σ*P*dW
    """
    def drift(t, P):
        return r * P * (1 - P / K)
    
    def difusao(t, P):
        return sigma * P
    
    simulador = SimuladorMonteCarlo(drift, difusao, metodo='milstein')
    return simulador.simular_ensemble(P0, tempo_final, dt, n_simulacoes)


def analisar_extincao(
    resultado_mc: ResultadoMonteCarlo,
    limiar: float = 1.0
) -> Dict[str, float]:
    """
    Analisa probabilidade e tempo de extinção.
    """
    trajs = resultado_mc.trajetorias
    tempo = resultado_mc.tempo
    
    # Probabilidade de extinção
    prob_ext = np.mean(np.any(trajs < limiar, axis=1))
    
    # Tempo médio de extinção (para trajetórias que extinguiram)
    tempos_ext = []
    for traj in trajs:
        idx = np.where(traj < limiar)[0]
        if len(idx) > 0:
            tempos_ext.append(tempo[idx[0]])
    
    tempo_medio_ext = np.mean(tempos_ext) if tempos_ext else np.inf
    
    return {
        'probabilidade_extincao': prob_ext,
        'tempo_medio_extincao': tempo_medio_ext,
        'n_extincoes': len(tempos_ext)
    }
