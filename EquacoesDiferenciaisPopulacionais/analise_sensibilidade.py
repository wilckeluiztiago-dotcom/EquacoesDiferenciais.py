"""
Módulo de Análise de Sensibilidade
===================================

Métodos para análise de sensibilidade de modelos populacionais:
- Análise local (derivadas)
- Análise global (Sobol, Morris)
- Quantificação de incerteza

Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Callable, Tuple, Dict, List
from dataclasses import dataclass
from scipy.stats import qmc


@dataclass
class ResultadoSobol:
    """Resultados da análise de Sobol."""
    S1: Dict[str, float]  # Índices de primeira ordem
    ST: Dict[str, float]  # Índices totais
    S2: Dict[str, float]  # Índices de segunda ordem (interações)


@dataclass
class ResultadoMorris:
    """Resultados do screening de Morris."""
    mu: Dict[str, float]      # Média dos efeitos elementares
    mu_star: Dict[str, float] # Média absoluta
    sigma: Dict[str, float]   # Desvio padrão


class AnaliseSensibilidadeLocal:
    """
    Análise de Sensibilidade Local
    ================================
    
    Baseada em derivadas parciais:
    
    S_i = (∂y/∂θ_i) * (θ_i/y)
    
    Sensibilidade relativa (elasticidade).
    """
    
    def __init__(self, modelo: Callable, parametros_nominais: Dict[str, float]):
        self.modelo = modelo
        self.theta = parametros_nominais
    
    def derivada_parcial(
        self,
        parametro: str,
        x: np.ndarray,
        h: float = 1e-6
    ) -> np.ndarray:
        """
        Calcula derivada parcial numérica.
        
        ∂y/∂θ ≈ (y(θ+h) - y(θ-h)) / (2h)
        """
        theta_p = self.theta.copy()
        theta_m = self.theta.copy()
        
        theta_p[parametro] += h
        theta_m[parametro] -= h
        
        y_p = self.modelo(x, **theta_p)
        y_m = self.modelo(x, **theta_m)
        
        return (y_p - y_m) / (2 * h)
    
    def sensibilidade_relativa(
        self,
        parametro: str,
        x: np.ndarray
    ) -> np.ndarray:
        """
        Calcula sensibilidade relativa (elasticidade).
        
        S = (∂y/∂θ) * (θ/y)
        """
        dy_dtheta = self.derivada_parcial(parametro, x)
        y = self.modelo(x, **self.theta)
        
        # Evitar divisão por zero
        with np.errstate(divide='ignore', invalid='ignore'):
            S = dy_dtheta * self.theta[parametro] / y
            S = np.where(np.isfinite(S), S, 0)
        
        return S
    
    def matriz_sensibilidade(
        self,
        x: np.ndarray
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Calcula matriz de sensibilidade para todos os parâmetros.
        """
        nomes = list(self.theta.keys())
        n_params = len(nomes)
        n_pontos = len(x)
        
        S = np.zeros((n_pontos, n_params))
        
        for j, nome in enumerate(nomes):
            S[:, j] = self.sensibilidade_relativa(nome, x)
        
        return S, nomes


class AnaliseSobol:
    """
    Análise de Sensibilidade Global de Sobol
    ==========================================
    
    Decompõe a variância do output:
    
    Var(Y) = Σ V_i + Σ V_{ij} + ... + V_{1,2,...,k}
    
    Índices de Sobol:
    - S_i = V_i / Var(Y)           (primeira ordem)
    - S_T_i = 1 - V_{~i} / Var(Y)  (total)
    
    Método de Saltelli para estimação eficiente.
    """
    
    def __init__(
        self,
        modelo: Callable,
        limites: Dict[str, Tuple[float, float]],
        n_amostras: int = 1024
    ):
        """
        Inicializa análise de Sobol.
        
        Args:
            modelo: Função y = f(x, params)
            limites: {param: (min, max)}
            n_amostras: Número de amostras base
        """
        self.modelo = modelo
        self.limites = limites
        self.n = n_amostras
        self.nomes_params = list(limites.keys())
        self.d = len(self.nomes_params)
    
    def _gerar_matrizes_saltelli(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Gera matrizes A e B usando Sobol sequence.
        """
        # Sobol sequence para amostragem quasi-Monte Carlo
        sampler = qmc.Sobol(d=self.d, scramble=True)
        amostras = sampler.random_base2(m=int(np.log2(self.n)))
        
        # Dividir em A e B
        A = amostras[:self.n // 2, :]
        B = amostras[self.n // 2:self.n, :]
        
        # Escalar para os limites
        for i, nome in enumerate(self.nomes_params):
            low, high = self.limites[nome]
            A[:, i] = low + A[:, i] * (high - low)
            B[:, i] = low + B[:, i] * (high - low)
        
        return A, B
    
    def _avaliar_modelo(
        self,
        params_array: np.ndarray,
        x: np.ndarray
    ) -> np.ndarray:
        """
        Avalia modelo para array de parâmetros.
        """
        n_amostras = params_array.shape[0]
        resultados = np.zeros(n_amostras)
        
        for i in range(n_amostras):
            params = dict(zip(self.nomes_params, params_array[i, :]))
            y = self.modelo(x, **params)
            resultados[i] = np.mean(y)  # Resumo escalar
        
        return resultados
    
    def calcular_indices(
        self,
        x: np.ndarray
    ) -> ResultadoSobol:
        """
        Calcula índices de Sobol.
        
        Args:
            x: Vetor de entrada (ex: tempo)
            
        Returns:
            ResultadoSobol
        """
        A, B = self._gerar_matrizes_saltelli()
        
        # Avaliar modelo
        f_A = self._avaliar_modelo(A, x)
        f_B = self._avaliar_modelo(B, x)
        
        # Variância total
        var_total = np.var(np.concatenate([f_A, f_B]))
        
        if var_total < 1e-10:
            # Modelo constante
            S1 = {nome: 0.0 for nome in self.nomes_params}
            ST = {nome: 0.0 for nome in self.nomes_params}
            return ResultadoSobol(S1=S1, ST=ST, S2={})
        
        S1 = {}
        ST = {}
        
        n_A = len(A)
        
        for j, nome in enumerate(self.nomes_params):
            # Matriz AB_j: A com coluna j de B
            AB_j = A.copy()
            AB_j[:, j] = B[:min(n_A, len(B)), j]
            
            # Matriz BA_j: B com coluna j de A
            BA_j = B.copy()
            BA_j[:, j] = A[:min(len(B), n_A), j]
            
            f_AB_j = self._avaliar_modelo(AB_j, x)
            f_BA_j = self._avaliar_modelo(BA_j, x)
            
            # Índice de primeira ordem
            V_j = np.mean(f_B * (f_AB_j - f_A))
            S1[nome] = V_j / var_total
            
            # Índice total
            V_Tj = 0.5 * np.mean((f_A - f_AB_j)**2)
            ST[nome] = V_Tj / var_total
        
        return ResultadoSobol(S1=S1, ST=ST, S2={})


class ScreeningMorris:
    """
    Método de Morris (Elementary Effects)
    ======================================
    
    Análise de screening para identificar parâmetros importantes.
    
    Efeito Elementar:
    EE_i = [f(x + e_i*Δ) - f(x)] / Δ
    
    Estatísticas:
    - μ_i: média dos EE (sensibilidade)
    - μ*_i: média absoluta (importância)
    - σ_i: desvio padrão (não-linearidade/interações)
    """
    
    def __init__(
        self,
        modelo: Callable,
        limites: Dict[str, Tuple[float, float]],
        n_trajetorias: int = 10,
        n_niveis: int = 4
    ):
        """
        Inicializa screening de Morris.
        
        Args:
            modelo: Função do modelo
            limites: {param: (min, max)}
            n_trajetorias: Número de trajetórias
            n_niveis: Níveis de discretização
        """
        self.modelo = modelo
        self.limites = limites
        self.r = n_trajetorias
        self.p = n_niveis
        self.nomes = list(limites.keys())
        self.k = len(self.nomes)
    
    def _gerar_trajetoria(self, rng: np.random.Generator) -> np.ndarray:
        """
        Gera uma trajetória de Morris.
        """
        delta = self.p / (2 * (self.p - 1))
        
        # Ponto inicial
        x0 = rng.choice(
            np.arange(0, 1 - delta + 0.01, 1/(self.p-1)),
            size=self.k
        )
        
        # Matriz de perturbação
        B = np.tril(np.ones((self.k + 1, self.k)), -1)
        
        # Matriz diagonal aleatória
        D = np.diag(rng.choice([-1, 1], size=self.k))
        
        # Matriz de permutação
        perm = rng.permutation(self.k)
        P = np.eye(self.k)[perm]
        
        # Trajetória
        J = np.ones((self.k + 1, self.k))
        trajetoria = (J * x0 + (delta/2) * ((2*B - J) @ D + J)) @ P
        
        # Garantir que está em [0, 1]
        trajetoria = np.clip(trajetoria, 0, 1)
        
        return trajetoria
    
    def _escalar_para_limites(self, x_norm: np.ndarray) -> np.ndarray:
        """
        Escala valores normalizados [0,1] para limites reais.
        """
        x_real = np.zeros_like(x_norm)
        
        for i, nome in enumerate(self.nomes):
            low, high = self.limites[nome]
            x_real[:, i] = low + x_norm[:, i] * (high - low)
        
        return x_real
    
    def calcular_efeitos(
        self,
        x_input: np.ndarray
    ) -> ResultadoMorris:
        """
        Calcula efeitos elementares.
        
        Args:
            x_input: Vetor de entrada para o modelo
            
        Returns:
            ResultadoMorris
        """
        rng = np.random.default_rng(42)
        
        # Armazenar EEs
        EE = {nome: [] for nome in self.nomes}
        
        delta = self.p / (2 * (self.p - 1))
        
        for _ in range(self.r):
            traj_norm = self._gerar_trajetoria(rng)
            traj_real = self._escalar_para_limites(traj_norm)
            
            # Avaliar modelo em cada ponto da trajetória
            valores = []
            for ponto in traj_real:
                params = dict(zip(self.nomes, ponto))
                y = self.modelo(x_input, **params)
                valores.append(np.mean(y))  # Resumo escalar
            
            # Calcular EEs
            for i in range(self.k):
                # Encontrar qual parâmetro mudou
                for j in range(self.k):
                    diff = traj_norm[i+1, j] - traj_norm[i, j]
                    if abs(diff) > 1e-10:
                        # Parâmetro j mudou
                        delta_real = (self.limites[self.nomes[j]][1] - 
                                     self.limites[self.nomes[j]][0]) * delta
                        ee = (valores[i+1] - valores[i]) / delta_real
                        EE[self.nomes[j]].append(ee)
                        break
        
        # Estatísticas
        mu = {}
        mu_star = {}
        sigma = {}
        
        for nome in self.nomes:
            if len(EE[nome]) > 0:
                mu[nome] = np.mean(EE[nome])
                mu_star[nome] = np.mean(np.abs(EE[nome]))
                sigma[nome] = np.std(EE[nome])
            else:
                mu[nome] = 0.0
                mu_star[nome] = 0.0
                sigma[nome] = 0.0
        
        return ResultadoMorris(mu=mu, mu_star=mu_star, sigma=sigma)


class AnaliseMonteCarlo:
    """
    Quantificação de Incerteza via Monte Carlo
    ============================================
    
    Propaga incerteza nos parâmetros para o output do modelo.
    """
    
    def __init__(
        self,
        modelo: Callable,
        distribuicoes: Dict[str, Tuple[str, Tuple]]
    ):
        """
        Inicializa análise Monte Carlo.
        
        Args:
            modelo: Função do modelo
            distribuicoes: {param: ('normal', (media, desvio))}
        """
        self.modelo = modelo
        self.distribuicoes = distribuicoes
    
    def amostrar_parametros(
        self,
        n_amostras: int,
        rng: np.random.Generator = None
    ) -> Dict[str, np.ndarray]:
        """
        Amostra parâmetros das distribuições especificadas.
        """
        if rng is None:
            rng = np.random.default_rng(42)
        
        amostras = {}
        
        for nome, (dist, params) in self.distribuicoes.items():
            if dist == 'normal':
                mu, sigma = params
                amostras[nome] = rng.normal(mu, sigma, n_amostras)
            
            elif dist == 'uniform':
                low, high = params
                amostras[nome] = rng.uniform(low, high, n_amostras)
            
            elif dist == 'lognormal':
                mu, sigma = params
                amostras[nome] = rng.lognormal(mu, sigma, n_amostras)
            
            elif dist == 'triangular':
                left, mode, right = params
                amostras[nome] = rng.triangular(left, mode, right, n_amostras)
            
            else:
                raise ValueError(f"Distribuição desconhecida: {dist}")
        
        return amostras
    
    def propagar_incerteza(
        self,
        x_input: np.ndarray,
        n_amostras: int = 1000
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Propaga incerteza nos parâmetros.
        
        Returns:
            (media, desvio_padrao, todas_saidas)
        """
        rng = np.random.default_rng(42)
        amostras_params = self.amostrar_parametros(n_amostras, rng)
        
        n_pontos = len(x_input)
        saidas = np.zeros((n_amostras, n_pontos))
        
        for i in range(n_amostras):
            params = {nome: amostras_params[nome][i] 
                     for nome in self.distribuicoes.keys()}
            saidas[i, :] = self.modelo(x_input, **params)
        
        media = np.mean(saidas, axis=0)
        desvio = np.std(saidas, axis=0)
        
        return media, desvio, saidas
    
    def calcular_percentis(
        self,
        saidas: np.ndarray,
        percentis: List[float] = [5, 25, 50, 75, 95]
    ) -> Dict[int, np.ndarray]:
        """
        Calcula percentis das saídas.
        """
        return {p: np.percentile(saidas, p, axis=0) for p in percentis}


# =============================================================================
# FUNÇÕES DE CONVENIÊNCIA
# =============================================================================

def analisar_sensibilidade_modelo(
    modelo: Callable,
    limites_parametros: Dict[str, Tuple[float, float]],
    x_input: np.ndarray,
    metodo: str = 'sobol'
) -> Dict:
    """
    Interface unificada para análise de sensibilidade.
    
    Args:
        modelo: Função do modelo
        limites_parametros: {param: (min, max)}
        x_input: Vetor de entrada
        metodo: 'sobol', 'morris', 'local'
        
    Returns:
        Resultados da análise
    """
    if metodo == 'sobol':
        analisador = AnaliseSobol(modelo, limites_parametros)
        resultado = analisador.calcular_indices(x_input)
        return {'S1': resultado.S1, 'ST': resultado.ST}
    
    elif metodo == 'morris':
        analisador = ScreeningMorris(modelo, limites_parametros)
        resultado = analisador.calcular_efeitos(x_input)
        return {'mu': resultado.mu, 'mu_star': resultado.mu_star, 'sigma': resultado.sigma}
    
    else:
        raise ValueError(f"Método desconhecido: {metodo}")
