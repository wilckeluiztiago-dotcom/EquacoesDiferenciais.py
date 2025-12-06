"""
Módulo de Solucionadores Numéricos
===================================

Implementação de métodos numéricos avançados para resolução de
equações diferenciais ordinárias, parciais e estocásticas.

Inclui:
- Métodos Runge-Kutta adaptativos (RK45, RK23, DOP853)
- Métodos implícitos (Radau, BDF)
- Euler-Maruyama e Milstein para SDEs
- Método de diferenças finitas para EDPs
- Métodos de splitting

Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Callable, Tuple, Optional, List, Dict
from dataclasses import dataclass
from scipy.integrate import solve_ivp, odeint
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve


@dataclass
class ResultadoODE:
    """Container para resultados de soluções de ODEs."""
    tempo: np.ndarray
    solucao: np.ndarray
    sucesso: bool
    mensagem: str
    n_avaliacoes: int
    metodo: str


@dataclass
class ResultadoEDP:
    """Container para resultados de soluções de EDPs."""
    tempo: np.ndarray
    espaco: np.ndarray
    solucao: np.ndarray  # Shape: (n_tempo, n_espaco)
    metodo: str


class SolucionadorRungeKutta:
    """
    Métodos de Runge-Kutta para ODEs
    =================================
    
    Implementa família de métodos RK explícitos:
    - RK4 clássico (ordem 4)
    - RK-Fehlberg 4(5) adaptativo
    - Dormand-Prince 8(5,3)
    
    Forma geral:
        k_i = f(t_n + c_i*h, y_n + h*Σ a_{ij}*k_j)
        y_{n+1} = y_n + h*Σ b_i*k_i
    """
    
    def __init__(self, metodo: str = 'RK45'):
        """
        Inicializa o solucionador RK.
        
        Args:
            metodo: 'RK4', 'RK45', 'DOP853'
        """
        self.metodo = metodo
        self._carregar_coeficientes()
    
    def _carregar_coeficientes(self):
        """Carrega tableau de Butcher para o método selecionado."""
        if self.metodo == 'RK4':
            # RK4 clássico
            self.c = np.array([0, 0.5, 0.5, 1.0])
            self.b = np.array([1/6, 1/3, 1/3, 1/6])
            self.A = np.array([
                [0, 0, 0, 0],
                [0.5, 0, 0, 0],
                [0, 0.5, 0, 0],
                [0, 0, 1, 0]
            ])
            self.ordem = 4
            
        elif self.metodo == 'RK45':
            # Dormand-Prince 5(4)
            self.c = np.array([0, 1/5, 3/10, 4/5, 8/9, 1, 1])
            self.b = np.array([35/384, 0, 500/1113, 125/192, -2187/6784, 11/84, 0])
            self.b_hat = np.array([5179/57600, 0, 7571/16695, 393/640, -92097/339200, 187/2100, 1/40])
            self.A = np.array([
                [0, 0, 0, 0, 0, 0, 0],
                [1/5, 0, 0, 0, 0, 0, 0],
                [3/40, 9/40, 0, 0, 0, 0, 0],
                [44/45, -56/15, 32/9, 0, 0, 0, 0],
                [19372/6561, -25360/2187, 64448/6561, -212/729, 0, 0, 0],
                [9017/3168, -355/33, 46732/5247, 49/176, -5103/18656, 0, 0],
                [35/384, 0, 500/1113, 125/192, -2187/6784, 11/84, 0]
            ])
            self.ordem = 5
    
    def passo_rk4(
        self,
        f: Callable,
        t: float,
        y: np.ndarray,
        h: float
    ) -> np.ndarray:
        """
        Um passo do método RK4 clássico.
        
        Args:
            f: Função f(t, y)
            t: Tempo atual
            y: Estado atual
            h: Passo de tempo
            
        Returns:
            Novo estado
        """
        k1 = f(t, y)
        k2 = f(t + h/2, y + h*k1/2)
        k3 = f(t + h/2, y + h*k2/2)
        k4 = f(t + h, y + h*k3)
        
        return y + h * (k1 + 2*k2 + 2*k3 + k4) / 6
    
    def passo_adaptativo(
        self,
        f: Callable,
        t: float,
        y: np.ndarray,
        h: float,
        tol: float = 1e-6
    ) -> Tuple[np.ndarray, float, float]:
        """
        Passo adaptativo usando estimativa de erro.
        
        Args:
            f: Função f(t, y)
            t: Tempo atual
            y: Estado atual
            h: Passo sugerido
            tol: Tolerância
            
        Returns:
            (novo_y, novo_h, erro)
        """
        # Calcular estágios
        k = np.zeros((7, len(y) if hasattr(y, '__len__') else 1))
        
        k[0] = f(t, y)
        for i in range(1, 7):
            yi = y + h * sum(self.A[i, j] * k[j] for j in range(i))
            k[i] = f(t + self.c[i] * h, yi)
        
        # Soluções de ordem 5 e 4
        y_new = y + h * sum(self.b[i] * k[i] for i in range(7))
        y_hat = y + h * sum(self.b_hat[i] * k[i] for i in range(7))
        
        # Estimativa de erro
        erro = np.max(np.abs(y_new - y_hat))
        
        # Ajustar passo
        if erro > 0:
            h_novo = h * min(2.0, max(0.1, 0.9 * (tol / erro) ** 0.2))
        else:
            h_novo = h * 2
        
        return y_new, h_novo, erro
    
    def resolver(
        self,
        f: Callable,
        intervalo_tempo: Tuple[float, float],
        y0: np.ndarray,
        dt: Optional[float] = None,
        tol: float = 1e-10
    ) -> ResultadoODE:
        """
        Resolve a ODE dy/dt = f(t, y).
        
        Args:
            f: Função do lado direito
            intervalo_tempo: (t0, tf)
            y0: Condição inicial
            dt: Passo de tempo (se None, usa adaptativo)
            tol: Tolerância para método adaptativo
            
        Returns:
            ResultadoODE
        """
        t0, tf = intervalo_tempo
        
        if self.metodo in ['RK45', 'DOP853', 'Radau', 'BDF']:
            # Usar scipy para métodos avançados
            sol = solve_ivp(
                f, 
                intervalo_tempo, 
                y0 if hasattr(y0, '__len__') else [y0],
                method=self.metodo,
                rtol=tol,
                atol=tol * 1e-3
            )
            
            return ResultadoODE(
                tempo=sol.t,
                solucao=sol.y.T if sol.y.ndim > 1 else sol.y,
                sucesso=sol.success,
                mensagem=sol.message,
                n_avaliacoes=sol.nfev,
                metodo=self.metodo
            )
        
        else:
            # Método RK4 com passo fixo
            if dt is None:
                dt = (tf - t0) / 1000
            
            n_passos = int((tf - t0) / dt)
            tempo = np.linspace(t0, tf, n_passos + 1)
            
            y = np.zeros((n_passos + 1, len(y0) if hasattr(y0, '__len__') else 1))
            y[0] = y0
            
            for i in range(n_passos):
                y[i+1] = self.passo_rk4(f, tempo[i], y[i], dt)
            
            return ResultadoODE(
                tempo=tempo,
                solucao=y.squeeze(),
                sucesso=True,
                mensagem="Integração RK4 completada",
                n_avaliacoes=4 * n_passos,
                metodo='RK4'
            )


class SolucionadorImplicito:
    """
    Métodos Implícitos para ODEs Stiff
    ====================================
    
    Para problemas stiff onde métodos explícitos são instáveis:
    - Euler Implícito (Backward Euler)
    - Método de Radau
    - BDF (Backward Differentiation Formula)
    
    Euler Implícito:
        y_{n+1} = y_n + h*f(t_{n+1}, y_{n+1})
        
    Requer solução de sistema não-linear a cada passo.
    """
    
    def __init__(self, metodo: str = 'Radau'):
        """
        Inicializa solucionador implícito.
        
        Args:
            metodo: 'euler_implicito', 'Radau', 'BDF'
        """
        self.metodo = metodo
    
    def euler_implicito_passo(
        self,
        f: Callable,
        t: float,
        y: float,
        h: float,
        max_iter: int = 50,
        tol: float = 1e-12
    ) -> float:
        """
        Um passo do Euler implícito usando Newton-Raphson.
        
        Args:
            f: Função f(t, y)
            t: Tempo atual
            y: Estado atual
            h: Passo de tempo
            max_iter: Iterações máximas
            tol: Tolerância
            
        Returns:
            Novo estado
        """
        # Chute inicial: Euler explícito
        y_new = y + h * f(t, y)
        
        # Iteração de Newton
        for _ in range(max_iter):
            F = y_new - y - h * f(t + h, y_new)
            
            # Derivada numérica
            eps = 1e-8
            dF = 1 - h * (f(t + h, y_new + eps) - f(t + h, y_new)) / eps
            
            delta = F / dF
            y_new = y_new - delta
            
            if abs(delta) < tol:
                break
        
        return y_new
    
    def resolver(
        self,
        f: Callable,
        intervalo_tempo: Tuple[float, float],
        y0: np.ndarray,
        tol: float = 1e-10
    ) -> ResultadoODE:
        """
        Resolve usando scipy.integrate.solve_ivp.
        
        Args:
            f: Função do lado direito
            intervalo_tempo: (t0, tf)
            y0: Condição inicial
            tol: Tolerância
            
        Returns:
            ResultadoODE
        """
        sol = solve_ivp(
            f,
            intervalo_tempo,
            y0 if hasattr(y0, '__len__') else [y0],
            method=self.metodo,
            rtol=tol,
            atol=tol * 1e-3
        )
        
        return ResultadoODE(
            tempo=sol.t,
            solucao=sol.y.T if sol.y.ndim > 1 else sol.y,
            sucesso=sol.success,
            mensagem=sol.message,
            n_avaliacoes=sol.nfev,
            metodo=self.metodo
        )


class SolucionadorSDE:
    """
    Solucionadores para Equações Diferenciais Estocásticas
    =======================================================
    
    Para SDEs da forma:
        dX = μ(X,t)dt + σ(X,t)dW
        
    Métodos:
    - Euler-Maruyama (ordem forte 0.5)
    - Milstein (ordem forte 1.0)
    - Método de Heun estocástico
    - Método de Runge-Kutta estocástico
    """
    
    def __init__(
        self,
        metodo: str = 'milstein',
        semente: int = 42
    ):
        """
        Inicializa solucionador SDE.
        
        Args:
            metodo: 'euler_maruyama', 'milstein', 'heun', 'srk'
            semente: Semente para reprodutibilidade
        """
        self.metodo = metodo
        self.rng = np.random.default_rng(semente)
    
    def euler_maruyama(
        self,
        drift: Callable,
        difusao: Callable,
        t: float,
        x: float,
        dt: float
    ) -> float:
        """
        Passo de Euler-Maruyama.
        
        X_{n+1} = X_n + μ*dt + σ*ΔW
        
        Ordem forte: 0.5
        Ordem fraca: 1.0
        """
        dW = self.rng.normal(0, np.sqrt(dt))
        return x + drift(t, x) * dt + difusao(t, x) * dW
    
    def milstein(
        self,
        drift: Callable,
        difusao: Callable,
        derivada_difusao: Callable,
        t: float,
        x: float,
        dt: float
    ) -> float:
        """
        Passo de Milstein.
        
        X_{n+1} = X_n + μ*dt + σ*ΔW + (1/2)*σ*σ'*(ΔW² - dt)
        
        Ordem forte: 1.0
        """
        dW = self.rng.normal(0, np.sqrt(dt))
        
        mu = drift(t, x)
        sig = difusao(t, x)
        dsig = derivada_difusao(t, x)
        
        termo_euler = x + mu * dt + sig * dW
        correcao_milstein = 0.5 * sig * dsig * (dW**2 - dt)
        
        return termo_euler + correcao_milstein
    
    def heun_estocastico(
        self,
        drift: Callable,
        difusao: Callable,
        t: float,
        x: float,
        dt: float
    ) -> float:
        """
        Método de Heun estocástico (predictor-corrector).
        
        Usa interpretação de Stratonovich.
        """
        dW = self.rng.normal(0, np.sqrt(dt))
        
        # Preditor
        x_pred = x + drift(t, x) * dt + difusao(t, x) * dW
        
        # Corretor (média)
        drift_media = 0.5 * (drift(t, x) + drift(t + dt, x_pred))
        difusao_media = 0.5 * (difusao(t, x) + difusao(t + dt, x_pred))
        
        return x + drift_media * dt + difusao_media * dW
    
    def resolver(
        self,
        drift: Callable,
        difusao: Callable,
        intervalo_tempo: Tuple[float, float],
        x0: float,
        n_passos: int,
        n_simulacoes: int = 1,
        derivada_difusao: Optional[Callable] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Resolve a SDE.
        
        Args:
            drift: Função μ(t, x)
            difusao: Função σ(t, x)
            intervalo_tempo: (t0, tf)
            x0: Condição inicial
            n_passos: Número de passos
            n_simulacoes: Número de trajetórias Monte Carlo
            derivada_difusao: ∂σ/∂x para Milstein
            
        Returns:
            (tempos, trajetorias)
        """
        t0, tf = intervalo_tempo
        dt = (tf - t0) / n_passos
        tempo = np.linspace(t0, tf, n_passos + 1)
        
        trajetorias = np.zeros((n_simulacoes, n_passos + 1))
        trajetorias[:, 0] = x0
        
        for sim in range(n_simulacoes):
            x = x0
            
            for i in range(n_passos):
                t = tempo[i]
                
                if self.metodo == 'euler_maruyama':
                    x = self.euler_maruyama(drift, difusao, t, x, dt)
                
                elif self.metodo == 'milstein':
                    if derivada_difusao is None:
                        # Aproximar derivada numericamente
                        def dsig(t, x):
                            h = x * 1e-8 if x != 0 else 1e-8
                            return (difusao(t, x + h) - difusao(t, x - h)) / (2 * h)
                        derivada_difusao = dsig
                    
                    x = self.milstein(drift, difusao, derivada_difusao, t, x, dt)
                
                elif self.metodo == 'heun':
                    x = self.heun_estocastico(drift, difusao, t, x, dt)
                
                trajetorias[sim, i + 1] = max(0, x)  # Garantir não-negatividade
        
        return tempo, trajetorias


class SolucionadorEDP:
    """
    Solucionador para Equações Diferenciais Parciais
    =================================================
    
    Para equações parabólicas (difusão-reação):
        ∂u/∂t = D*∂²u/∂x² + f(u)
        
    Métodos:
    - Diferenças finitas explícitas (FTCS)
    - Diferenças finitas implícitas (BTCS)
    - Crank-Nicolson
    - Método de linhas
    """
    
    def __init__(
        self,
        metodo: str = 'crank_nicolson',
        condicao_contorno: str = 'neumann'
    ):
        """
        Inicializa solucionador EDP.
        
        Args:
            metodo: 'ftcs', 'btcs', 'crank_nicolson', 'mol'
            condicao_contorno: 'dirichlet' ou 'neumann'
        """
        self.metodo = metodo
        self.cc = condicao_contorno
    
    def construir_matriz_laplaciano(
        self,
        n_pontos: int,
        dx: float
    ) -> np.ndarray:
        """
        Constrói matriz de discretização do Laplaciano.
        
        ∂²u/∂x² ≈ (u_{i-1} - 2u_i + u_{i+1}) / dx²
        """
        coef = 1.0 / (dx ** 2)
        
        # Diagonais
        diag_principal = -2 * coef * np.ones(n_pontos)
        diag_off = coef * np.ones(n_pontos - 1)
        
        # Matriz esparsa
        L = diags([diag_off, diag_principal, diag_off], [-1, 0, 1]).toarray()
        
        # Condições de contorno
        if self.cc == 'neumann':
            # Fluxo zero: ∂u/∂x = 0 nas bordas
            L[0, 0] = -coef
            L[-1, -1] = -coef
        else:  # Dirichlet
            # Valor fixo nas bordas (linha já está correta)
            pass
        
        return L
    
    def ftcs(
        self,
        u0: np.ndarray,
        D: float,
        dx: float,
        dt: float,
        n_passos: int,
        fonte: Optional[Callable] = None
    ) -> np.ndarray:
        """
        Forward Time, Central Space (explícito).
        
        Estabilidade: D*dt/dx² ≤ 0.5
        """
        n_x = len(u0)
        r = D * dt / (dx ** 2)
        
        # Verificar estabilidade
        if r > 0.5:
            print(f"Aviso: r = {r:.4f} > 0.5, pode ser instável!")
        
        # Histórico de soluções
        u = np.zeros((n_passos + 1, n_x))
        u[0, :] = u0
        
        for n in range(n_passos):
            u_n = u[n, :]
            
            # Termo de difusão
            difusao = np.zeros(n_x)
            difusao[1:-1] = r * (u_n[:-2] - 2*u_n[1:-1] + u_n[2:])
            
            # Condições de contorno
            if self.cc == 'neumann':
                difusao[0] = r * (u_n[1] - u_n[0])
                difusao[-1] = r * (u_n[-2] - u_n[-1])
            
            # Termo fonte
            if fonte is not None:
                f = fonte(u_n)
            else:
                f = 0
            
            u[n + 1, :] = u_n + difusao + dt * f
        
        return u
    
    def crank_nicolson(
        self,
        u0: np.ndarray,
        D: float,
        dx: float,
        dt: float,
        n_passos: int,
        fonte: Optional[Callable] = None
    ) -> np.ndarray:
        """
        Método de Crank-Nicolson (implícito, incondicionalmente estável).
        
        (I - r/2*L)*u^{n+1} = (I + r/2*L)*u^n + dt*f
        """
        n_x = len(u0)
        r = D * dt / (dx ** 2)
        
        # Matrizes
        L = self.construir_matriz_laplaciano(n_x, dx)
        I = np.eye(n_x)
        
        A = I - 0.5 * dt * D * L  # Lado esquerdo
        B = I + 0.5 * dt * D * L  # Lado direito
        
        # Histórico
        u = np.zeros((n_passos + 1, n_x))
        u[0, :] = u0
        
        for n in range(n_passos):
            rhs = B @ u[n, :]
            
            if fonte is not None:
                rhs += dt * fonte(u[n, :])
            
            u[n + 1, :] = np.linalg.solve(A, rhs)
        
        return u
    
    def metodo_linhas(
        self,
        u0: np.ndarray,
        D: float,
        dx: float,
        tempo_final: float,
        fonte: Optional[Callable] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Método das linhas: discretiza espaço, usa ODE solver no tempo.
        """
        n_x = len(u0)
        L = self.construir_matriz_laplaciano(n_x, dx)
        
        def f(t, u):
            termo_difusao = D * L @ u
            if fonte is not None:
                termo_difusao += fonte(u)
            return termo_difusao
        
        sol = solve_ivp(
            f,
            (0, tempo_final),
            u0,
            method='RK45',
            dense_output=True
        )
        
        return sol.t, sol.y.T
    
    def resolver(
        self,
        u0: np.ndarray,
        D: float,
        dominio_espacial: Tuple[float, float],
        tempo_final: float,
        n_passos_tempo: int,
        fonte: Optional[Callable] = None
    ) -> ResultadoEDP:
        """
        Interface unificada para resolução de EDPs.
        """
        x0, xf = dominio_espacial
        n_x = len(u0)
        dx = (xf - x0) / (n_x - 1)
        dt = tempo_final / n_passos_tempo
        
        espaco = np.linspace(x0, xf, n_x)
        tempo = np.linspace(0, tempo_final, n_passos_tempo + 1)
        
        if self.metodo == 'ftcs':
            solucao = self.ftcs(u0, D, dx, dt, n_passos_tempo, fonte)
        
        elif self.metodo == 'crank_nicolson':
            solucao = self.crank_nicolson(u0, D, dx, dt, n_passos_tempo, fonte)
        
        elif self.metodo == 'mol':
            tempo, solucao = self.metodo_linhas(u0, D, dx, tempo_final, fonte)
        
        else:
            raise ValueError(f"Método desconhecido: {self.metodo}")
        
        return ResultadoEDP(
            tempo=tempo,
            espaco=espaco,
            solucao=solucao,
            metodo=self.metodo
        )


class SolucionadorSplitting:
    """
    Métodos de Splitting (Decomposição Operatorial)
    ================================================
    
    Para equações da forma:
        du/dt = (A + B)u
        
    Onde A e B são operadores mais simples.
    
    Métodos:
    - Lie-Trotter (ordem 1)
    - Strang (ordem 2)
    - Yoshida (ordem 4)
    """
    
    @staticmethod
    def lie_trotter(
        u: np.ndarray,
        operador_A: Callable,
        operador_B: Callable,
        dt: float
    ) -> np.ndarray:
        """
        Splitting de Lie-Trotter.
        
        e^{(A+B)dt} ≈ e^{A*dt} * e^{B*dt}
        
        Erro: O(dt)
        """
        u_temp = operador_A(u, dt)
        return operador_B(u_temp, dt)
    
    @staticmethod
    def strang(
        u: np.ndarray,
        operador_A: Callable,
        operador_B: Callable,
        dt: float
    ) -> np.ndarray:
        """
        Splitting de Strang.
        
        e^{(A+B)dt} ≈ e^{A*dt/2} * e^{B*dt} * e^{A*dt/2}
        
        Erro: O(dt²)
        """
        u_temp1 = operador_A(u, dt/2)
        u_temp2 = operador_B(u_temp1, dt)
        return operador_A(u_temp2, dt/2)
    
    @staticmethod
    def yoshida4(
        u: np.ndarray,
        operador_A: Callable,
        operador_B: Callable,
        dt: float
    ) -> np.ndarray:
        """
        Splitting de Yoshida (ordem 4).
        
        Usa composição do Strang com passos diferentes.
        """
        # Constantes de Yoshida
        w1 = 1.0 / (2 - 2**(1/3))
        w0 = 1 - 2*w1
        
        # Três passos de Strang com pesos
        u = SolucionadorSplitting.strang(u, operador_A, operador_B, w1*dt)
        u = SolucionadorSplitting.strang(u, operador_A, operador_B, w0*dt)
        u = SolucionadorSplitting.strang(u, operador_A, operador_B, w1*dt)
        
        return u


# =============================================================================
# FUNÇÕES DE CONVENIÊNCIA
# =============================================================================

def resolver_ode(
    f: Callable,
    intervalo: Tuple[float, float],
    y0: np.ndarray,
    metodo: str = 'DOP853',
    tol: float = 1e-12
) -> ResultadoODE:
    """
    Interface simplificada para resolver ODEs.
    
    Args:
        f: Função f(t, y)
        intervalo: (t0, tf)
        y0: Condição inicial
        metodo: Método numérico
        tol: Tolerância
        
    Returns:
        ResultadoODE
    """
    if metodo in ['RK4', 'RK45', 'DOP853']:
        solver = SolucionadorRungeKutta(metodo)
    else:
        solver = SolucionadorImplicito(metodo)
    
    return solver.resolver(f, intervalo, y0, tol=tol)


def resolver_sde(
    drift: Callable,
    difusao: Callable,
    intervalo: Tuple[float, float],
    x0: float,
    n_passos: int = 10000,
    n_simulacoes: int = 1000,
    metodo: str = 'milstein'
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Interface simplificada para resolver SDEs.
    """
    solver = SolucionadorSDE(metodo)
    return solver.resolver(drift, difusao, intervalo, x0, n_passos, n_simulacoes)


def resolver_edp_difusao_reacao(
    u0: np.ndarray,
    D: float,
    dominio: Tuple[float, float],
    tempo_final: float,
    n_passos: int = 1000,
    fonte: Optional[Callable] = None,
    metodo: str = 'crank_nicolson'
) -> ResultadoEDP:
    """
    Interface simplificada para EDPs de difusão-reação.
    """
    solver = SolucionadorEDP(metodo)
    return solver.resolver(u0, D, dominio, tempo_final, n_passos, fonte)
