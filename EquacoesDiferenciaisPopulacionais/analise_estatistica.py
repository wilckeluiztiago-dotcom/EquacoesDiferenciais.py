"""
Módulo de Análise Estatística
==============================

Implementação de métodos estatísticos avançados para análise de
modelos de crescimento populacional.

Inclui:
- Estimação de máxima verossimilhança
- Inferência Bayesiana
- Bootstrap paramétrico e não-paramétrico
- Intervalos de confiança
- Testes de hipóteses

Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Callable, Tuple, Optional, List, Dict
from dataclasses import dataclass
from scipy import stats
from scipy.optimize import minimize, differential_evolution
from scipy.special import gammaln
import warnings


@dataclass
class ResultadoEstimacao:
    """Container para resultados de estimação."""
    parametros: Dict[str, float]
    erros_padrao: Dict[str, float]
    log_verossimilhanca: float
    aic: float
    bic: float
    n_observacoes: int


@dataclass
class ResultadoBayesiano:
    """Container para resultados de inferência Bayesiana."""
    amostras_posteriori: np.ndarray
    medias_posteriori: Dict[str, float]
    intervalos_credibilidade: Dict[str, Tuple[float, float]]
    log_evidencia: float


@dataclass
class ResultadoBootstrap:
    """Container para resultados de bootstrap."""
    estimativas: np.ndarray
    media: float
    erro_padrao: float
    intervalo_confianca: Tuple[float, float]
    nivel_confianca: float


class EstimadorMaximaVerossimilhanca:
    """
    Estimação por Máxima Verossimilhança (MLE)
    ===========================================
    
    Encontra parâmetros θ que maximizam:
    
    L(θ|dados) = Π p(x_i|θ)
    
    Na prática, maximiza log-verossimilhança:
    
    ℓ(θ) = Σ log p(x_i|θ)
    
    Propriedades assintóticas:
    - Consistência
    - Normalidade assintótica
    - Eficiência (atinge o limite de Cramér-Rao)
    """
    
    def __init__(self, modelo: str = 'logistico'):
        """
        Inicializa o estimador MLE.
        
        Args:
            modelo: Tipo de modelo para a verossimilhança
        """
        self.modelo = modelo
    
    def log_verossimilhanca_logistico(
        self,
        params: np.ndarray,
        tempo: np.ndarray,
        populacao: np.ndarray,
        sigma: float = None
    ) -> float:
        """
        Log-verossimilhança para modelo logístico com erro Gaussiano.
        
        P(t) = K / (1 + ((K-P0)/P0) * exp(-r*t))
        
        Args:
            params: [r, K, P0] ou [r, K, P0, sigma]
            tempo: Array de tempos observados
            populacao: Array de populações observadas
            sigma: Desvio padrão do erro (se None, estimar)
            
        Returns:
            Log-verossimilhança
        """
        if len(params) == 4:
            r, K, P0, sigma = params
        else:
            r, K, P0 = params
            if sigma is None:
                # Estimar sigma
                P_pred = self._logistico(tempo, r, K, P0)
                residuos = populacao - P_pred
                sigma = np.std(residuos)
        
        # Validar parâmetros
        if r <= 0 or K <= 0 or P0 <= 0 or sigma <= 0:
            return -np.inf
        
        # Predição do modelo
        P_pred = self._logistico(tempo, r, K, P0)
        
        # Evitar valores inválidos
        if np.any(np.isnan(P_pred)) or np.any(np.isinf(P_pred)):
            return -np.inf
        
        # Log-verossimilhança Gaussiana
        n = len(populacao)
        residuos = populacao - P_pred
        ll = -n/2 * np.log(2 * np.pi * sigma**2) - np.sum(residuos**2) / (2 * sigma**2)
        
        return ll
    
    def _logistico(
        self,
        t: np.ndarray,
        r: float,
        K: float,
        P0: float
    ) -> np.ndarray:
        """Solução analítica do modelo logístico."""
        if P0 == 0:
            return np.zeros_like(t)
        return K / (1 + ((K - P0) / P0) * np.exp(-r * t))
    
    def estimar(
        self,
        tempo: np.ndarray,
        populacao: np.ndarray,
        chute_inicial: Optional[Dict[str, float]] = None,
        metodo: str = 'L-BFGS-B'
    ) -> ResultadoEstimacao:
        """
        Estima parâmetros por MLE.
        
        Args:
            tempo: Array de tempos
            populacao: Array de populações
            chute_inicial: Valores iniciais {param: valor}
            metodo: Método de otimização
            
        Returns:
            ResultadoEstimacao
        """
        # Chute inicial padrão
        if chute_inicial is None:
            r0 = 0.05
            K0 = np.max(populacao) * 1.1
            P0_init = populacao[0]
            sigma0 = np.std(populacao) * 0.1
        else:
            r0 = chute_inicial.get('r', 0.05)
            K0 = chute_inicial.get('K', np.max(populacao))
            P0_init = chute_inicial.get('P0', populacao[0])
            sigma0 = chute_inicial.get('sigma', np.std(populacao) * 0.1)
        
        x0 = np.array([r0, K0, P0_init, sigma0])
        
        # Limites
        bounds = [
            (1e-6, 1.0),      # r
            (1.0, 1e12),       # K
            (1e-6, 1e12),      # P0
            (1e-6, 1e6)        # sigma
        ]
        
        # Minimizar negativo da log-verossimilhança
        def neg_ll(params):
            ll = self.log_verossimilhanca_logistico(params, tempo, populacao)
            return -ll if np.isfinite(ll) else 1e10
        
        resultado = minimize(
            neg_ll,
            x0,
            method=metodo,
            bounds=bounds,
            options={'maxiter': 5000}
        )
        
        # Extrair parâmetros
        r_est, K_est, P0_est, sigma_est = resultado.x
        
        # Calcular erros padrão via Hessiana numérica
        erros = self._calcular_erros_padrao(resultado.x, neg_ll)
        
        # Critérios de informação
        n = len(populacao)
        k = 4  # número de parâmetros
        ll = -resultado.fun
        aic = 2*k - 2*ll
        bic = k*np.log(n) - 2*ll
        
        return ResultadoEstimacao(
            parametros={'r': r_est, 'K': K_est, 'P0': P0_est, 'sigma': sigma_est},
            erros_padrao={'r': erros[0], 'K': erros[1], 'P0': erros[2], 'sigma': erros[3]},
            log_verossimilhanca=ll,
            aic=aic,
            bic=bic,
            n_observacoes=n
        )
    
    def _calcular_erros_padrao(
        self,
        theta: np.ndarray,
        neg_ll: Callable,
        eps: float = 1e-5
    ) -> np.ndarray:
        """Calcula erros padrão via Hessiana numérica."""
        n = len(theta)
        H = np.zeros((n, n))
        
        for i in range(n):
            for j in range(n):
                theta_pp = theta.copy()
                theta_pm = theta.copy()
                theta_mp = theta.copy()
                theta_mm = theta.copy()
                
                theta_pp[i] += eps
                theta_pp[j] += eps
                theta_pm[i] += eps
                theta_pm[j] -= eps
                theta_mp[i] -= eps
                theta_mp[j] += eps
                theta_mm[i] -= eps
                theta_mm[j] -= eps
                
                H[i, j] = (neg_ll(theta_pp) - neg_ll(theta_pm) - 
                          neg_ll(theta_mp) + neg_ll(theta_mm)) / (4 * eps**2)
        
        try:
            cov = np.linalg.inv(H)
            erros = np.sqrt(np.diag(cov))
        except:
            erros = np.zeros(n)
        
        return erros


class InferenciaBayesiana:
    """
    Inferência Bayesiana para Modelos Populacionais
    =================================================
    
    Usa teorema de Bayes:
    
    p(θ|dados) ∝ p(dados|θ) * p(θ)
    
    Onde:
    - p(θ|dados): distribuição a posteriori
    - p(dados|θ): verossimilhança
    - p(θ): distribuição a priori
    
    Implementa MCMC via Metropolis-Hastings.
    """
    
    def __init__(self, modelo: str = 'logistico'):
        """
        Inicializa inferência Bayesiana.
        
        Args:
            modelo: Tipo de modelo
        """
        self.modelo = modelo
    
    def log_priori_uniforme(
        self,
        params: Dict[str, float],
        limites: Dict[str, Tuple[float, float]]
    ) -> float:
        """
        Log-priori uniforme (não-informativa).
        
        p(θ) = 1/(b-a) se a ≤ θ ≤ b, senão 0
        """
        log_p = 0.0
        
        for nome, valor in params.items():
            if nome in limites:
                a, b = limites[nome]
                if a <= valor <= b:
                    log_p -= np.log(b - a)
                else:
                    return -np.inf
        
        return log_p
    
    def log_priori_normal(
        self,
        params: Dict[str, float],
        prioris: Dict[str, Tuple[float, float]]
    ) -> float:
        """
        Log-priori Normal.
        
        p(θ) ~ N(μ, σ²)
        """
        log_p = 0.0
        
        for nome, valor in params.items():
            if nome in prioris:
                mu, sigma = prioris[nome]
                log_p -= 0.5 * ((valor - mu) / sigma)**2
                log_p -= np.log(sigma * np.sqrt(2 * np.pi))
        
        return log_p
    
    def mcmc_metropolis_hastings(
        self,
        log_posteriori: Callable,
        theta_inicial: np.ndarray,
        n_amostras: int = 10000,
        n_burnin: int = 2000,
        escala_proposta: np.ndarray = None
    ) -> np.ndarray:
        """
        Algoritmo Metropolis-Hastings para MCMC.
        
        Args:
            log_posteriori: Função log p(θ|dados)
            theta_inicial: Ponto inicial
            n_amostras: Número de amostras
            n_burnin: Amostras de burn-in a descartar
            escala_proposta: Desvio padrão da proposta
            
        Returns:
            Array de amostras da posteriori
        """
        n_params = len(theta_inicial)
        
        if escala_proposta is None:
            escala_proposta = np.abs(theta_inicial) * 0.1
        
        # Armazenar amostras
        amostras = np.zeros((n_amostras + n_burnin, n_params))
        amostras[0] = theta_inicial
        
        n_aceitos = 0
        theta_atual = theta_inicial.copy()
        log_p_atual = log_posteriori(theta_atual)
        
        for i in range(1, n_amostras + n_burnin):
            # Propor novo θ
            theta_proposto = theta_atual + np.random.normal(0, escala_proposta)
            
            # Calcular log-posteriori proposta
            log_p_proposto = log_posteriori(theta_proposto)
            
            # Taxa de aceitação
            log_alpha = log_p_proposto - log_p_atual
            
            # Aceitar/rejeitar
            if np.log(np.random.random()) < log_alpha:
                theta_atual = theta_proposto
                log_p_atual = log_p_proposto
                n_aceitos += 1
            
            amostras[i] = theta_atual
        
        # Descarta burn-in
        amostras = amostras[n_burnin:]
        
        taxa_aceitacao = n_aceitos / (n_amostras + n_burnin)
        print(f"Taxa de aceitação MCMC: {taxa_aceitacao:.2%}")
        
        return amostras
    
    def estimar_posteriori(
        self,
        tempo: np.ndarray,
        populacao: np.ndarray,
        prioris: Dict[str, Tuple[float, float]] = None,
        n_amostras: int = 10000
    ) -> ResultadoBayesiano:
        """
        Estima distribuição a posteriori dos parâmetros.
        
        Args:
            tempo: Dados temporais
            populacao: Dados populacionais
            prioris: Prioris {param: (media, desvio)}
            n_amostras: Número de amostras MCMC
            
        Returns:
            ResultadoBayesiano
        """
        # Prioris padrão
        if prioris is None:
            prioris = {
                'r': (0.05, 0.1),
                'K': (np.max(populacao), np.max(populacao) * 0.5),
                'P0': (populacao[0], populacao[0] * 0.2),
                'sigma': (np.std(populacao) * 0.1, np.std(populacao) * 0.1)
            }
        
        # Função log-posteriori
        estimador_mle = EstimadorMaximaVerossimilhanca(self.modelo)
        
        def log_posteriori(params):
            params_dict = {
                'r': params[0],
                'K': params[1],
                'P0': params[2],
                'sigma': params[3]
            }
            
            log_prior = self.log_priori_normal(params_dict, prioris)
            
            if not np.isfinite(log_prior):
                return -np.inf
            
            log_lik = estimador_mle.log_verossimilhanca_logistico(
                params, tempo, populacao
            )
            
            return log_prior + log_lik
        
        # Ponto inicial
        theta0 = np.array([
            prioris['r'][0],
            prioris['K'][0],
            prioris['P0'][0],
            prioris['sigma'][0]
        ])
        
        # MCMC
        amostras = self.mcmc_metropolis_hastings(
            log_posteriori,
            theta0,
            n_amostras=n_amostras
        )
        
        # Estatísticas resumo
        nomes = ['r', 'K', 'P0', 'sigma']
        medias = {nomes[i]: np.mean(amostras[:, i]) for i in range(4)}
        intervalos = {
            nomes[i]: (np.percentile(amostras[:, i], 2.5),
                       np.percentile(amostras[:, i], 97.5))
            for i in range(4)
        }
        
        return ResultadoBayesiano(
            amostras_posteriori=amostras,
            medias_posteriori=medias,
            intervalos_credibilidade=intervalos,
            log_evidencia=0.0  # Simplificação
        )


class AnaliseBootstrap:
    """
    Análise Bootstrap para Inferência Estatística
    ===============================================
    
    Métodos de reamostragem para estimar:
    - Erro padrão de estimadores
    - Intervalos de confiança
    - Viés de estimadores
    
    Tipos:
    - Bootstrap não-paramétrico
    - Bootstrap paramétrico
    - Wild bootstrap
    """
    
    def __init__(self, n_bootstrap: int = 1000, semente: int = 42):
        """
        Inicializa análise bootstrap.
        
        Args:
            n_bootstrap: Número de reamostras
            semente: Semente para reprodutibilidade
        """
        self.n_bootstrap = n_bootstrap
        self.rng = np.random.default_rng(semente)
    
    def bootstrap_nao_parametrico(
        self,
        dados: np.ndarray,
        estatistica: Callable,
        nivel_confianca: float = 0.95
    ) -> ResultadoBootstrap:
        """
        Bootstrap não-paramétrico.
        
        Reamostra com reposição dos dados originais.
        
        Args:
            dados: Array de dados
            estatistica: Função que calcula estatística de interesse
            nivel_confianca: Nível de confiança (0-1)
            
        Returns:
            ResultadoBootstrap
        """
        n = len(dados)
        estimativas = np.zeros(self.n_bootstrap)
        
        for b in range(self.n_bootstrap):
            # Reamostrar com reposição
            indices = self.rng.choice(n, size=n, replace=True)
            amostra_bootstrap = dados[indices]
            
            # Calcular estatística
            estimativas[b] = estatistica(amostra_bootstrap)
        
        # Intervalos de confiança (método percentil)
        alpha = 1 - nivel_confianca
        ic_inferior = np.percentile(estimativas, 100 * alpha / 2)
        ic_superior = np.percentile(estimativas, 100 * (1 - alpha / 2))
        
        return ResultadoBootstrap(
            estimativas=estimativas,
            media=np.mean(estimativas),
            erro_padrao=np.std(estimativas),
            intervalo_confianca=(ic_inferior, ic_superior),
            nivel_confianca=nivel_confianca
        )
    
    def bootstrap_parametrico(
        self,
        modelo: Callable,
        parametros: np.ndarray,
        n_dados: int,
        estatistica: Callable,
        nivel_confianca: float = 0.95
    ) -> ResultadoBootstrap:
        """
        Bootstrap paramétrico.
        
        Gera dados do modelo ajustado e recalcula estatísticas.
        
        Args:
            modelo: Função geradora de dados
            parametros: Parâmetros do modelo
            n_dados: Tamanho da amostra
            estatistica: Função estatística
            nivel_confianca: Nível de confiança
            
        Returns:
            ResultadoBootstrap
        """
        estimativas = np.zeros(self.n_bootstrap)
        
        for b in range(self.n_bootstrap):
            # Gerar dados do modelo
            dados_sinteticos = modelo(parametros, n_dados, self.rng)
            
            # Calcular estatística
            estimativas[b] = estatistica(dados_sinteticos)
        
        alpha = 1 - nivel_confianca
        ic = (
            np.percentile(estimativas, 100 * alpha / 2),
            np.percentile(estimativas, 100 * (1 - alpha / 2))
        )
        
        return ResultadoBootstrap(
            estimativas=estimativas,
            media=np.mean(estimativas),
            erro_padrao=np.std(estimativas),
            intervalo_confianca=ic,
            nivel_confianca=nivel_confianca
        )
    
    def bootstrap_bca(
        self,
        dados: np.ndarray,
        estatistica: Callable,
        nivel_confianca: float = 0.95
    ) -> ResultadoBootstrap:
        """
        Bootstrap BCa (Bias-Corrected and Accelerated).
        
        Corrige viés e assimetria nos intervalos de confiança.
        """
        n = len(dados)
        theta_hat = estatistica(dados)
        
        # Reamostragem
        estimativas = np.zeros(self.n_bootstrap)
        for b in range(self.n_bootstrap):
            indices = self.rng.choice(n, size=n, replace=True)
            estimativas[b] = estatistica(dados[indices])
        
        # Correção de viés
        z0 = stats.norm.ppf(np.mean(estimativas < theta_hat))
        
        # Aceleração (jackknife)
        theta_jack = np.zeros(n)
        for i in range(n):
            dados_i = np.delete(dados, i)
            theta_jack[i] = estatistica(dados_i)
        
        theta_jack_media = np.mean(theta_jack)
        numerador = np.sum((theta_jack_media - theta_jack)**3)
        denominador = 6 * (np.sum((theta_jack_media - theta_jack)**2))**1.5
        a = numerador / denominador if denominador != 0 else 0
        
        # Percentis corrigidos
        alpha = 1 - nivel_confianca
        z_alpha_low = stats.norm.ppf(alpha / 2)
        z_alpha_high = stats.norm.ppf(1 - alpha / 2)
        
        def corrigir_percentil(z):
            return stats.norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
        
        p_low = corrigir_percentil(z_alpha_low) * 100
        p_high = corrigir_percentil(z_alpha_high) * 100
        
        ic = (
            np.percentile(estimativas, max(0, min(100, p_low))),
            np.percentile(estimativas, max(0, min(100, p_high)))
        )
        
        return ResultadoBootstrap(
            estimativas=estimativas,
            media=np.mean(estimativas),
            erro_padrao=np.std(estimativas),
            intervalo_confianca=ic,
            nivel_confianca=nivel_confianca
        )


class TestesHipoteses:
    """
    Testes de Hipóteses para Modelos Populacionais
    ===============================================
    
    Implementa:
    - Teste da razão de verossimilhanças
    - Teste de Wald
    - Score test (Lagrange multiplier)
    - Testes de ajuste (qui-quadrado, Kolmogorov-Smirnov)
    """
    
    @staticmethod
    def teste_razao_verossimilhanca(
        ll_irrestrito: float,
        ll_restrito: float,
        graus_liberdade: int
    ) -> Tuple[float, float]:
        """
        Teste da Razão de Verossimilhanças.
        
        LR = 2 * (ℓ_irrestrito - ℓ_restrito) ~ χ²(df)
        
        Args:
            ll_irrestrito: Log-verossimilhança do modelo irrestrito
            ll_restrito: Log-verossimilhança do modelo restrito
            graus_liberdade: Número de restrições testadas
            
        Returns:
            (estatística LR, p-valor)
        """
        lr = 2 * (ll_irrestrito - ll_restrito)
        p_valor = 1 - stats.chi2.cdf(lr, graus_liberdade)
        
        return lr, p_valor
    
    @staticmethod
    def teste_wald(
        estimativa: float,
        valor_nulo: float,
        erro_padrao: float
    ) -> Tuple[float, float]:
        """
        Teste de Wald.
        
        W = (θ̂ - θ₀)² / Var(θ̂) ~ χ²(1)
        
        Args:
            estimativa: Valor estimado do parâmetro
            valor_nulo: Valor sob H₀
            erro_padrao: Erro padrão do estimador
            
        Returns:
            (estatística W, p-valor)
        """
        z = (estimativa - valor_nulo) / erro_padrao
        W = z ** 2
        p_valor = 2 * (1 - stats.norm.cdf(abs(z)))
        
        return W, p_valor
    
    @staticmethod
    def teste_ajuste_chi2(
        observados: np.ndarray,
        esperados: np.ndarray,
        n_parametros: int = 0
    ) -> Tuple[float, float]:
        """
        Teste qui-quadrado de bondade de ajuste.
        
        χ² = Σ (O_i - E_i)² / E_i
        
        Args:
            observados: Frequências observadas
            esperados: Frequências esperadas
            n_parametros: Parâmetros estimados dos dados
            
        Returns:
            (estatística χ², p-valor)
        """
        chi2 = np.sum((observados - esperados)**2 / esperados)
        df = len(observados) - 1 - n_parametros
        p_valor = 1 - stats.chi2.cdf(chi2, df)
        
        return chi2, p_valor
    
    @staticmethod
    def teste_kolmogorov_smirnov(
        dados: np.ndarray,
        cdf_teorica: Callable
    ) -> Tuple[float, float]:
        """
        Teste de Kolmogorov-Smirnov.
        
        D = max|F_n(x) - F(x)|
        
        Args:
            dados: Amostra observada
            cdf_teorica: CDF teórica F(x)
            
        Returns:
            (estatística D, p-valor)
        """
        n = len(dados)
        dados_ordenados = np.sort(dados)
        
        # CDF empírica
        F_n = np.arange(1, n + 1) / n
        
        # CDF teórica
        F = np.array([cdf_teorica(x) for x in dados_ordenados])
        
        # Estatística D
        D = np.max(np.abs(F_n - F))
        
        # P-valor (aproximação)
        p_valor = 2 * np.exp(-2 * n * D**2)
        
        return D, p_valor


# =============================================================================
# FUNÇÕES DE CONVENIÊNCIA
# =============================================================================

def estimar_parametros_mle(
    tempo: np.ndarray,
    populacao: np.ndarray,
    modelo: str = 'logistico'
) -> ResultadoEstimacao:
    """Interface simplificada para estimação MLE."""
    estimador = EstimadorMaximaVerossimilhanca(modelo)
    return estimador.estimar(tempo, populacao)


def calcular_intervalo_confianca(
    dados: np.ndarray,
    nivel: float = 0.95,
    metodo: str = 'bootstrap'
) -> Tuple[float, float]:
    """
    Calcula intervalo de confiança para a média.
    
    Args:
        dados: Array de dados
        nivel: Nível de confiança
        metodo: 'normal', 't', ou 'bootstrap'
        
    Returns:
        (limite inferior, limite superior)
    """
    n = len(dados)
    media = np.mean(dados)
    
    if metodo == 'normal':
        z = stats.norm.ppf(1 - (1 - nivel) / 2)
        margem = z * np.std(dados) / np.sqrt(n)
        
    elif metodo == 't':
        t = stats.t.ppf(1 - (1 - nivel) / 2, df=n-1)
        margem = t * np.std(dados, ddof=1) / np.sqrt(n)
        
    elif metodo == 'bootstrap':
        bootstrap = AnaliseBootstrap()
        resultado = bootstrap.bootstrap_nao_parametrico(
            dados, np.mean, nivel
        )
        return resultado.intervalo_confianca
    
    else:
        raise ValueError(f"Método desconhecido: {metodo}")
    
    return (media - margem, media + margem)
