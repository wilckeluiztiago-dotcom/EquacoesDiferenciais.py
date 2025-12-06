"""
Módulo de Estimação de Parâmetros
==================================

Métodos avançados para estimação de parâmetros em modelos
de equações diferenciais populacionais.

Inclui:
- Ajuste de curvas não-linear
- Filtro de Kalman
- Filtro de Partículas (SMC)
- Otimização global (Differential Evolution, PSO)

Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Callable, Tuple, Optional, List, Dict
from dataclasses import dataclass
from scipy.optimize import minimize, differential_evolution, curve_fit
from scipy.linalg import inv, cholesky


@dataclass
class ResultadoKalman:
    """Container para resultados do Filtro de Kalman."""
    tempo: np.ndarray
    estados_estimados: np.ndarray
    covariancias: np.ndarray
    inovacoes: np.ndarray
    log_verossimilhanca: float


@dataclass
class ResultadoParticulas:
    """Container para resultados do Filtro de Partículas."""
    tempo: np.ndarray
    estados_estimados: np.ndarray
    pesos: np.ndarray
    ess_historico: np.ndarray  # Effective Sample Size


class AjusteNaoLinear:
    """
    Ajuste de Curvas Não-Linear
    ============================
    
    Minimiza a soma de quadrados dos resíduos:
    
    S(θ) = Σ [y_i - f(x_i, θ)]²
    
    Usando métodos:
    - Levenberg-Marquardt
    - Trust Region Reflective
    - Dog-leg
    """
    
    def __init__(self, modelo: Callable):
        """
        Inicializa ajustador.
        
        Args:
            modelo: Função f(x, *params) a ajustar
        """
        self.modelo = modelo
    
    def ajustar(
        self,
        x_dados: np.ndarray,
        y_dados: np.ndarray,
        chute_inicial: np.ndarray,
        limites: Tuple[np.ndarray, np.ndarray] = (-np.inf, np.inf),
        metodo: str = 'lm'
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Ajusta modelo aos dados.
        
        Args:
            x_dados: Variável independente
            y_dados: Variável dependente
            chute_inicial: Valores iniciais dos parâmetros
            limites: (limites_inf, limites_sup)
            metodo: 'lm', 'trf', 'dogbox'
            
        Returns:
            (parâmetros_ótimos, covariância)
        """
        try:
            popt, pcov = curve_fit(
                self.modelo,
                x_dados,
                y_dados,
                p0=chute_inicial,
                bounds=limites,
                method=metodo,
                maxfev=10000
            )
            return popt, pcov
        except RuntimeError as e:
            print(f"Ajuste falhou: {e}")
            return chute_inicial, np.zeros((len(chute_inicial), len(chute_inicial)))
    
    def calcular_r2(
        self,
        y_dados: np.ndarray,
        y_modelo: np.ndarray
    ) -> float:
        """
        Calcula coeficiente de determinação R².
        
        R² = 1 - SS_res / SS_tot
        """
        ss_res = np.sum((y_dados - y_modelo)**2)
        ss_tot = np.sum((y_dados - np.mean(y_dados))**2)
        
        return 1 - ss_res / ss_tot
    
    def calcular_rmse(
        self,
        y_dados: np.ndarray,
        y_modelo: np.ndarray
    ) -> float:
        """
        Calcula RMSE (Root Mean Square Error).
        """
        return np.sqrt(np.mean((y_dados - y_modelo)**2))


class FiltroKalman:
    """
    Filtro de Kalman para Sistemas Lineares-Gaussianos
    ====================================================
    
    Modelo de estado:
        x_{k+1} = A*x_k + B*u_k + w_k    (w ~ N(0, Q))
    Modelo de observação:
        y_k = H*x_k + v_k                (v ~ N(0, R))
    
    Algoritmo:
    1. Predição:
        x̂_{k|k-1} = A*x̂_{k-1}
        P_{k|k-1} = A*P_{k-1}*A' + Q
        
    2. Atualização:
        K_k = P_{k|k-1}*H' * (H*P_{k|k-1}*H' + R)^{-1}
        x̂_k = x̂_{k|k-1} + K_k*(y_k - H*x̂_{k|k-1})
        P_k = (I - K_k*H)*P_{k|k-1}
    """
    
    def __init__(
        self,
        A: np.ndarray,
        H: np.ndarray,
        Q: np.ndarray,
        R: np.ndarray
    ):
        """
        Inicializa Filtro de Kalman.
        
        Args:
            A: Matriz de transição de estado
            H: Matriz de observação
            Q: Covariância do ruído de processo
            R: Covariância do ruído de medição
        """
        self.A = np.asarray(A)
        self.H = np.asarray(H)
        self.Q = np.asarray(Q)
        self.R = np.asarray(R)
        
        self.n = self.A.shape[0]  # Dimensão do estado
    
    def filtrar(
        self,
        observacoes: np.ndarray,
        x0: np.ndarray,
        P0: np.ndarray
    ) -> ResultadoKalman:
        """
        Executa filtro de Kalman.
        
        Args:
            observacoes: Array de observações (n_tempo, n_obs)
            x0: Estado inicial
            P0: Covariância inicial
            
        Returns:
            ResultadoKalman
        """
        n_tempo = len(observacoes)
        
        # Armazenamento
        x_hat = np.zeros((n_tempo, self.n))
        P = np.zeros((n_tempo, self.n, self.n))
        inovacoes = np.zeros(n_tempo)
        log_lik = 0.0
        
        # Estado inicial
        x = x0.copy()
        P_atual = P0.copy()
        
        for k in range(n_tempo):
            # == Predição ==
            x_pred = self.A @ x
            P_pred = self.A @ P_atual @ self.A.T + self.Q
            
            # == Atualização ==
            # Inovação
            y_pred = self.H @ x_pred
            inovacao = observacoes[k] - y_pred
            inovacoes[k] = inovacao
            
            # Covariância da inovação
            S = self.H @ P_pred @ self.H.T + self.R
            
            # Ganho de Kalman
            K = P_pred @ self.H.T @ inv(S)
            
            # Atualização do estado
            x = x_pred + K @ inovacao
            P_atual = (np.eye(self.n) - K @ self.H) @ P_pred
            
            # Armazenar
            x_hat[k] = x
            P[k] = P_atual
            
            # Log-verossimilhança
            log_lik -= 0.5 * (np.log(np.abs(S)) + inovacao**2 / S)
        
        return ResultadoKalman(
            tempo=np.arange(n_tempo),
            estados_estimados=x_hat,
            covariancias=P,
            inovacoes=inovacoes,
            log_verossimilhanca=float(log_lik)
        )


class FiltroKalmanEstendido:
    """
    Filtro de Kalman Estendido (EKF)
    =================================
    
    Para sistemas não-lineares:
        x_{k+1} = f(x_k, u_k) + w_k
        y_k = h(x_k) + v_k
    
    Linearização via Jacobiano:
        F_k = ∂f/∂x |_{x̂_k}
        H_k = ∂h/∂x |_{x̂_{k|k-1}}
    """
    
    def __init__(
        self,
        f: Callable,
        h: Callable,
        jacobiano_f: Callable,
        jacobiano_h: Callable,
        Q: np.ndarray,
        R: np.ndarray
    ):
        """
        Inicializa EKF.
        
        Args:
            f: Função de transição f(x)
            h: Função de observação h(x)
            jacobiano_f: Jacobiano de f
            jacobiano_h: Jacobiano de h
            Q: Covariância do processo
            R: Covariância da medição
        """
        self.f = f
        self.h = h
        self.F = jacobiano_f
        self.H = jacobiano_h
        self.Q = Q
        self.R = R
    
    def filtrar(
        self,
        observacoes: np.ndarray,
        x0: np.ndarray,
        P0: np.ndarray
    ) -> ResultadoKalman:
        """Executa EKF."""
        n_tempo = len(observacoes)
        n = len(x0)
        
        x_hat = np.zeros((n_tempo, n))
        P = np.zeros((n_tempo, n, n))
        inovacoes = np.zeros(n_tempo)
        log_lik = 0.0
        
        x = x0.copy()
        P_atual = P0.copy()
        
        for k in range(n_tempo):
            # Predição
            x_pred = self.f(x)
            F_k = self.F(x)
            P_pred = F_k @ P_atual @ F_k.T + self.Q
            
            # Atualização
            H_k = self.H(x_pred)
            y_pred = self.h(x_pred)
            inovacao = observacoes[k] - y_pred
            
            S = H_k @ P_pred @ H_k.T + self.R
            K = P_pred @ H_k.T @ inv(S)
            
            x = x_pred + K @ inovacao
            P_atual = (np.eye(n) - K @ H_k) @ P_pred
            
            x_hat[k] = x
            P[k] = P_atual
            inovacoes[k] = inovacao
            
            log_lik -= 0.5 * (np.log(np.abs(S)) + inovacao**2 / S)
        
        return ResultadoKalman(
            tempo=np.arange(n_tempo),
            estados_estimados=x_hat,
            covariancias=P,
            inovacoes=inovacoes,
            log_verossimilhanca=float(log_lik)
        )


class FiltroParticulas:
    """
    Filtro de Partículas (Sequential Monte Carlo)
    ==============================================
    
    Para sistemas não-lineares e não-Gaussianos.
    
    Representa a distribuição a posteriori por conjunto de partículas:
        p(x_k|y_{1:k}) ≈ Σ w_k^i * δ(x - x_k^i)
    
    Algoritmo:
    1. Amostragem: x_k^i ~ p(x_k|x_{k-1}^i)
    2. Pesos: w_k^i ∝ w_{k-1}^i * p(y_k|x_k^i)
    3. Reamostragem se ESS < limiar
    """
    
    def __init__(
        self,
        transicao: Callable,
        verossimilhanca: Callable,
        n_particulas: int = 1000,
        semente: int = 42
    ):
        """
        Inicializa Filtro de Partículas.
        
        Args:
            transicao: p(x_k|x_{k-1}), retorna amostra
            verossimilhanca: p(y_k|x_k), retorna log-peso
            n_particulas: Número de partículas
            semente: Semente aleatória
        """
        self.transicao = transicao
        self.verossimilhanca = verossimilhanca
        self.n_particulas = n_particulas
        self.rng = np.random.default_rng(semente)
    
    def _reamostrar(
        self,
        particulas: np.ndarray,
        pesos: np.ndarray
    ) -> np.ndarray:
        """
        Reamostragem sistemática.
        """
        N = len(pesos)
        posicoes = (np.arange(N) + self.rng.random()) / N
        
        indices = np.zeros(N, dtype=int)
        soma_acumulada = np.cumsum(pesos)
        
        i, j = 0, 0
        while i < N:
            if posicoes[i] < soma_acumulada[j]:
                indices[i] = j
                i += 1
            else:
                j += 1
        
        return particulas[indices]
    
    def _calcular_ess(self, pesos: np.ndarray) -> float:
        """
        Calcula Effective Sample Size.
        
        ESS = 1 / Σ(w^i)²
        """
        return 1.0 / np.sum(pesos**2)
    
    def filtrar(
        self,
        observacoes: np.ndarray,
        particulas_iniciais: np.ndarray,
        limiar_ess: float = 0.5
    ) -> ResultadoParticulas:
        """
        Executa Filtro de Partículas.
        
        Args:
            observacoes: Array de observações
            particulas_iniciais: Partículas iniciais (n_particulas, dim)
            limiar_ess: Limiar para reamostragem (fração de N)
            
        Returns:
            ResultadoParticulas
        """
        n_tempo = len(observacoes)
        N = self.n_particulas
        
        particulas = particulas_iniciais.copy()
        pesos = np.ones(N) / N
        
        estados = np.zeros(n_tempo)
        historico_pesos = np.zeros((n_tempo, N))
        ess_hist = np.zeros(n_tempo)
        
        for k in range(n_tempo):
            # Transição
            particulas = np.array([
                self.transicao(p, self.rng) for p in particulas
            ])
            
            # Atualizar pesos
            log_pesos = np.array([
                self.verossimilhanca(p, observacoes[k]) for p in particulas
            ])
            
            # Normalizar (em log para estabilidade)
            log_pesos_max = np.max(log_pesos)
            pesos_nao_norm = np.exp(log_pesos - log_pesos_max)
            pesos = pesos_nao_norm / np.sum(pesos_nao_norm)
            
            # ESS
            ess = self._calcular_ess(pesos)
            ess_hist[k] = ess
            
            # Reamostrar se necessário
            if ess < limiar_ess * N:
                particulas = self._reamostrar(particulas, pesos)
                pesos = np.ones(N) / N
            
            # Estimativa do estado
            estados[k] = np.sum(pesos * particulas.flatten())
            historico_pesos[k] = pesos
        
        return ResultadoParticulas(
            tempo=np.arange(n_tempo),
            estados_estimados=estados,
            pesos=historico_pesos,
            ess_historico=ess_hist
        )


class OtimizadorGlobal:
    """
    Métodos de Otimização Global
    =============================
    
    Para problemas com múltiplos mínimos locais:
    - Differential Evolution (DE)
    - Particle Swarm Optimization (PSO)
    - Simulated Annealing
    - Basin Hopping
    """
    
    def __init__(self, metodo: str = 'differential_evolution'):
        """
        Inicializa otimizador global.
        
        Args:
            metodo: 'de', 'pso', 'sa', 'basinhopping'
        """
        self.metodo = metodo
    
    def otimizar_de(
        self,
        objetivo: Callable,
        limites: List[Tuple[float, float]],
        maxiter: int = 1000,
        populacao: int = 15,
        mutacao: Tuple[float, float] = (0.5, 1.0),
        recombinacao: float = 0.7,
        semente: int = 42
    ) -> Tuple[np.ndarray, float]:
        """
        Differential Evolution.
        
        Args:
            objetivo: Função a minimizar
            limites: [(min, max)] para cada parâmetro
            maxiter: Iterações máximas
            populacao: Tamanho da população (multiplicador)
            mutacao: Fator de mutação
            recombinacao: Taxa de recombinação
            semente: Semente aleatória
            
        Returns:
            (parâmetros_ótimos, valor_objetivo)
        """
        resultado = differential_evolution(
            objetivo,
            limites,
            maxiter=maxiter,
            popsize=populacao,
            mutation=mutacao,
            recombination=recombinacao,
            seed=semente,
            polish=True,
            disp=False
        )
        
        return resultado.x, resultado.fun
    
    def otimizar_pso(
        self,
        objetivo: Callable,
        limites: List[Tuple[float, float]],
        n_particulas: int = 50,
        maxiter: int = 500,
        w: float = 0.7,
        c1: float = 1.5,
        c2: float = 1.5,
        semente: int = 42
    ) -> Tuple[np.ndarray, float]:
        """
        Particle Swarm Optimization.
        
        Atualização de velocidade:
        v_i = w*v_i + c1*r1*(pbest_i - x_i) + c2*r2*(gbest - x_i)
        
        Args:
            objetivo: Função a minimizar
            limites: [(min, max)] para cada parâmetro
            n_particulas: Número de partículas
            maxiter: Iterações máximas
            w: Inércia
            c1: Coeficiente cognitivo
            c2: Coeficiente social
            semente: Semente
            
        Returns:
            (parâmetros_ótimos, valor_objetivo)
        """
        rng = np.random.default_rng(semente)
        
        n_dim = len(limites)
        lim_inf = np.array([l[0] for l in limites])
        lim_sup = np.array([l[1] for l in limites])
        
        # Inicializar partículas
        X = rng.uniform(lim_inf, lim_sup, (n_particulas, n_dim))
        V = rng.uniform(-1, 1, (n_particulas, n_dim)) * (lim_sup - lim_inf) * 0.1
        
        # Melhores locais e global
        pbest = X.copy()
        pbest_val = np.array([objetivo(x) for x in X])
        
        gbest_idx = np.argmin(pbest_val)
        gbest = pbest[gbest_idx].copy()
        gbest_val = pbest_val[gbest_idx]
        
        # Iteração
        for _ in range(maxiter):
            r1 = rng.random((n_particulas, n_dim))
            r2 = rng.random((n_particulas, n_dim))
            
            # Atualizar velocidade
            V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
            
            # Limitar velocidade
            v_max = (lim_sup - lim_inf) * 0.2
            V = np.clip(V, -v_max, v_max)
            
            # Atualizar posição
            X = X + V
            X = np.clip(X, lim_inf, lim_sup)
            
            # Avaliar
            valores = np.array([objetivo(x) for x in X])
            
            # Atualizar melhores
            melhorou = valores < pbest_val
            pbest[melhorou] = X[melhorou]
            pbest_val[melhorou] = valores[melhorou]
            
            if np.min(valores) < gbest_val:
                gbest_idx = np.argmin(valores)
                gbest = X[gbest_idx].copy()
                gbest_val = valores[gbest_idx]
        
        return gbest, gbest_val
    
    def otimizar(
        self,
        objetivo: Callable,
        limites: List[Tuple[float, float]],
        **kwargs
    ) -> Tuple[np.ndarray, float]:
        """
        Interface unificada para otimização.
        """
        if self.metodo == 'de' or self.metodo == 'differential_evolution':
            return self.otimizar_de(objetivo, limites, **kwargs)
        elif self.metodo == 'pso':
            return self.otimizar_pso(objetivo, limites, **kwargs)
        else:
            raise ValueError(f"Método desconhecido: {self.metodo}")


# =============================================================================
# FUNÇÕES DE CONVENIÊNCIA
# =============================================================================

def ajustar_modelo_populacional(
    tempo: np.ndarray,
    populacao: np.ndarray,
    modelo: str = 'logistico'
) -> Dict[str, float]:
    """
    Ajusta modelo populacional aos dados.
    
    Args:
        tempo: Array de tempos
        populacao: Array de populações
        modelo: 'malthus', 'logistico', 'gompertz'
        
    Returns:
        Dicionário de parâmetros estimados
    """
    if modelo == 'malthus':
        def f(t, r, P0):
            return P0 * np.exp(r * t)
        p0 = [0.05, populacao[0]]
        bounds = ([0, 0], [1, 1e12])
        
    elif modelo == 'logistico':
        def f(t, r, K, P0):
            return K / (1 + ((K - P0) / P0) * np.exp(-r * t))
        p0 = [0.05, np.max(populacao) * 1.1, populacao[0]]
        bounds = ([0, 0, 0], [1, 1e12, 1e12])
        
    elif modelo == 'gompertz':
        def f(t, r, K, P0):
            return K * np.exp(np.log(P0 / K) * np.exp(-r * t))
        p0 = [0.05, np.max(populacao) * 1.1, populacao[0]]
        bounds = ([0, 0, 0], [1, 1e12, 1e12])
    
    else:
        raise ValueError(f"Modelo desconhecido: {modelo}")
    
    ajustador = AjusteNaoLinear(f)
    popt, _ = ajustador.ajustar(tempo, populacao, p0, bounds)
    
    if modelo == 'malthus':
        return {'r': popt[0], 'P0': popt[1]}
    else:
        return {'r': popt[0], 'K': popt[1], 'P0': popt[2]}
