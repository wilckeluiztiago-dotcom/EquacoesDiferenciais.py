"""
Módulo de Derivadas Fracionárias
=================================

Implementação de cálculo fracionário para equações diferenciais
de ordem não-inteira em modelagem populacional.

Inclui:
- Derivada de Caputo
- Derivada de Riemann-Liouville
- Derivada de Grünwald-Letnikov
- Funções de Mittag-Leffler
- Solucionadores para EDFs

Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Callable, Tuple, List, Optional
from scipy.special import gamma as funcao_gamma
from scipy.integrate import quad
from dataclasses import dataclass


@dataclass
class ResultadoEDFracionaria:
    """Container para resultados de EDFs."""
    tempo: np.ndarray
    solucao: np.ndarray
    ordem: float
    metodo: str
    erro_estimado: Optional[np.ndarray] = None


class DerivadaCaputo:
    """
    Derivada Fracionária de Caputo
    ===============================
    
    Definição:
    
    D_t^α f(t) = (1/Γ(n-α)) * ∫₀ᵗ f^(n)(s) / (t-s)^(α-n+1) ds
    
    Onde:
        - α: ordem da derivada (não necessariamente inteiro)
        - n = ⌈α⌉ (menor inteiro maior ou igual a α)
        - Γ: função gamma
        
    Propriedades importantes:
        1. D^α c = 0 para constantes (como derivada usual)
        2. Condições iniciais usuais (f(0), f'(0), ...)
        3. Apropriada para problemas de valor inicial
    """
    
    def __init__(self, ordem: float):
        """
        Inicializa a derivada de Caputo.
        
        Args:
            ordem: Ordem α da derivada (deve ser > 0)
        """
        if ordem <= 0:
            raise ValueError("Ordem deve ser positiva")
        
        self.alpha = ordem
        self.n = int(np.ceil(ordem))  # Menor inteiro >= α
        
    def calcular_integral(
        self,
        derivada_n: Callable,
        t: float,
        t0: float = 0.0
    ) -> float:
        """
        Calcula a derivada de Caputo via integração numérica.
        
        Args:
            derivada_n: Função f^(n)(s)
            t: Tempo final
            t0: Tempo inicial
            
        Returns:
            Valor da derivada fracionária em t
        """
        if t <= t0:
            return 0.0
        
        alpha = self.alpha
        n = self.n
        
        # Prefator
        coef = 1.0 / funcao_gamma(n - alpha)
        
        # Função integrando
        def integrando(s):
            if s >= t:
                return 0.0
            return derivada_n(s) / (t - s)**(alpha - n + 1)
        
        # Integração numérica (evitar singularidade em s=t)
        resultado, _ = quad(integrando, t0, t - 1e-10)
        
        return coef * resultado
    
    def discretizar_grunwald_letnikov(
        self,
        vetor_funcao: np.ndarray,
        dt: float,
        n_termos: Optional[int] = None
    ) -> np.ndarray:
        """
        Discretização usando coeficientes de Grünwald-Letnikov.
        
        D^α f(t_n) ≈ (1/dt^α) * Σⱼ₌₀ⁿ w_j * f(t_{n-j})
        
        Args:
            vetor_funcao: Array de valores da função
            dt: Passo de tempo
            n_termos: Número máximo de termos (memória finita)
            
        Returns:
            Array de derivadas fracionárias
        """
        alpha = self.alpha
        N = len(vetor_funcao)
        
        if n_termos is None:
            n_termos = N
        
        # Coeficientes de GL
        coefs = self._coeficientes_gl(alpha, n_termos)
        
        # Calcular derivada em cada ponto
        derivada = np.zeros(N)
        
        for n in range(N):
            soma = 0.0
            k_max = min(n + 1, n_termos)
            
            for j in range(k_max):
                if n - j >= 0:
                    soma += coefs[j] * vetor_funcao[n - j]
            
            derivada[n] = soma / (dt ** alpha)
        
        return derivada
    
    def _coeficientes_gl(self, alpha: float, n: int) -> np.ndarray:
        """
        Calcula coeficientes de Grünwald-Letnikov.
        
        w_j = (-1)^j * C(α, j)
        
        Recorrência: w_0 = 1, w_j = w_{j-1} * (1 - (α+1)/j)
        """
        coefs = np.zeros(n)
        coefs[0] = 1.0
        
        for j in range(1, n):
            coefs[j] = coefs[j-1] * (1 - (alpha + 1) / j)
        
        return coefs


class DerivadaRiemannLiouville:
    """
    Derivada Fracionária de Riemann-Liouville
    ==========================================
    
    Definição:
    
    D_t^α f(t) = (1/Γ(n-α)) * (d/dt)^n ∫₀ᵗ f(s) / (t-s)^(α-n+1) ds
    
    Diferença para Caputo:
        - RL: diferencia depois de integrar
        - Caputo: integra depois de diferenciar
        
    Relação:
        D^α_RL f = D^α_C f + Σ_{k=0}^{n-1} f^(k)(0) * t^{k-α} / Γ(k+1-α)
    """
    
    def __init__(self, ordem: float):
        """
        Inicializa a derivada de Riemann-Liouville.
        
        Args:
            ordem: Ordem α da derivada
        """
        if ordem <= 0:
            raise ValueError("Ordem deve ser positiva")
        
        self.alpha = ordem
        self.n = int(np.ceil(ordem))
    
    def converter_para_caputo(
        self,
        derivada_rl: float,
        t: float,
        condicoes_iniciais: List[float]
    ) -> float:
        """
        Converte derivada RL para Caputo.
        
        D^α_C f = D^α_RL f - Σ_{k=0}^{n-1} f^(k)(0) * t^{k-α} / Γ(k+1-α)
        
        Args:
            derivada_rl: Valor da derivada RL
            t: Tempo
            condicoes_iniciais: [f(0), f'(0), ..., f^(n-1)(0)]
            
        Returns:
            Valor da derivada de Caputo
        """
        alpha = self.alpha
        n = self.n
        
        correcao = 0.0
        for k in range(min(len(condicoes_iniciais), n)):
            termo = condicoes_iniciais[k] * t**(k - alpha)
            termo /= funcao_gamma(k + 1 - alpha)
            correcao += termo
        
        return derivada_rl - correcao


class IntegralFracionaria:
    """
    Integral Fracionária de Riemann-Liouville
    ==========================================
    
    Definição:
    
    I^α f(t) = (1/Γ(α)) * ∫₀ᵗ (t-s)^{α-1} * f(s) ds
    
    Propriedades:
        - I^α I^β = I^{α+β} (semigrupo)
        - D^α I^α f = f
        - I^α D^α f = f - Σ f^(k)(0) * t^k / k!
    """
    
    def __init__(self, ordem: float):
        """
        Inicializa a integral fracionária.
        
        Args:
            ordem: Ordem α da integral
        """
        if ordem <= 0:
            raise ValueError("Ordem deve ser positiva")
        
        self.alpha = ordem
    
    def calcular(
        self,
        funcao: Callable,
        t: float,
        t0: float = 0.0
    ) -> float:
        """
        Calcula a integral fracionária.
        
        Args:
            funcao: Função a integrar
            t: Limite superior
            t0: Limite inferior
            
        Returns:
            Valor da integral fracionária
        """
        if t <= t0:
            return 0.0
        
        alpha = self.alpha
        coef = 1.0 / funcao_gamma(alpha)
        
        def integrando(s):
            return (t - s)**(alpha - 1) * funcao(s)
        
        resultado, _ = quad(integrando, t0, t)
        
        return coef * resultado
    
    def discretizar(
        self,
        vetor_funcao: np.ndarray,
        dt: float
    ) -> np.ndarray:
        """
        Discretização usando regra do produto-retângulo.
        
        I^α f(t_n) ≈ dt^α * Σⱼ b_j * f(t_{n-j})
        
        Args:
            vetor_funcao: Array de valores
            dt: Passo de tempo
            
        Returns:
            Array de integrais fracionárias
        """
        alpha = self.alpha
        N = len(vetor_funcao)
        
        integral = np.zeros(N)
        coefs = self._coeficientes_integracao(alpha, N)
        
        for n in range(N):
            soma = 0.0
            for j in range(n + 1):
                soma += coefs[n - j] * vetor_funcao[j]
            
            integral[n] = (dt ** alpha) * soma
        
        return integral
    
    def _coeficientes_integracao(self, alpha: float, n: int) -> np.ndarray:
        """
        Coeficientes para integração fracionária.
        
        b_j = ((j+1)^α - j^α) / Γ(α+1)
        """
        coefs = np.zeros(n)
        inv_gamma = 1.0 / funcao_gamma(alpha + 1)
        
        for j in range(n):
            coefs[j] = ((j + 1)**alpha - j**alpha) * inv_gamma
        
        return coefs


class FuncaoMittagLeffler:
    """
    Função de Mittag-Leffler
    =========================
    
    Definição:
    
    E_{α,β}(z) = Σₖ₌₀^∞ z^k / Γ(αk + β)
    
    Casos especiais:
        - E_{1,1}(z) = exp(z)
        - E_{2,1}(-z²) = cos(z)
        - E_{0.5,1}(√z) relacionado a erf
        
    Fundamental para soluções de EDFs:
        D^α y = λy  →  y(t) = y₀ * E_α(λ*t^α)
    """
    
    def __init__(self, alpha: float, beta: float = 1.0):
        """
        Inicializa a função de Mittag-Leffler.
        
        Args:
            alpha: Primeiro parâmetro (> 0)
            beta: Segundo parâmetro (> 0)
        """
        if alpha <= 0 or beta <= 0:
            raise ValueError("Parâmetros devem ser positivos")
        
        self.alpha = alpha
        self.beta = beta
    
    def avaliar(
        self,
        z: complex,
        n_termos: int = 200,
        tolerancia: float = 1e-16
    ) -> complex:
        """
        Avalia E_{α,β}(z) usando série truncada.
        
        Args:
            z: Argumento (pode ser complexo)
            n_termos: Número máximo de termos
            tolerancia: Critério de convergência
            
        Returns:
            Valor da função
        """
        alpha = self.alpha
        beta = self.beta
        
        resultado = 0.0
        
        for k in range(n_termos):
            termo = (z ** k) / funcao_gamma(alpha * k + beta)
            resultado += termo
            
            # Verificar convergência
            if abs(termo) < tolerancia * abs(resultado):
                break
        
        return resultado
    
    def avaliar_array(
        self,
        z_array: np.ndarray,
        n_termos: int = 200
    ) -> np.ndarray:
        """
        Avalia para array de argumentos.
        
        Args:
            z_array: Array de argumentos
            n_termos: Termos da série
            
        Returns:
            Array de valores
        """
        return np.array([self.avaliar(z, n_termos) for z in z_array])
    
    def derivada(
        self,
        z: float,
        n_termos: int = 200
    ) -> float:
        """
        Calcula a derivada d/dz E_{α,β}(z).
        
        d/dz E_{α,β}(z) = (1/α) * [E_{α,β-1}(z) - (β-1)*E_{α,β}(z)] / z
        
        Para z ≠ 0.
        """
        if z == 0:
            return 1.0 / funcao_gamma(self.alpha + self.beta)
        
        E1 = FuncaoMittagLeffler(self.alpha, self.beta - 1).avaliar(z, n_termos)
        E2 = self.avaliar(z, n_termos)
        
        return (1.0 / self.alpha) * (E1 - (self.beta - 1) * E2) / z
    
    def assintota_z_grande(self, z: float) -> float:
        """
        Comportamento assintótico para |z| → ∞.
        
        Para z real > 0 e 0 < α < 2:
        E_{α,β}(z) ~ (1/α) * z^{(1-β)/α} * exp(z^{1/α})
        """
        alpha = self.alpha
        beta = self.beta
        
        if z <= 0:
            return 0.0
        
        termo1 = (1.0 / alpha) * z ** ((1 - beta) / alpha)
        termo2 = np.exp(z ** (1.0 / alpha))
        
        return termo1 * termo2


class SolucionadorEDFracionaria:
    """
    Solucionador para Equações Diferenciais Fracionárias
    =====================================================
    
    Resolve EDFs da forma:
    
    D^α y(t) = f(t, y)
    
    Com condições iniciais y(0), y'(0), ..., y^(n-1)(0)
    
    Métodos disponíveis:
        - Adams-Bashforth-Moulton fracionário
        - Predictor-Corrector
        - Diethelm-Ford
    """
    
    def __init__(self, ordem: float, condicoes_iniciais: List[float]):
        """
        Inicializa o solucionador.
        
        Args:
            ordem: Ordem α da derivada fracionária
            condicoes_iniciais: [y(0), y'(0), ...]
        """
        self.alpha = ordem
        self.n_ceil = int(np.ceil(ordem))
        self.y0 = condicoes_iniciais
        
        # Pré-calcular coeficientes
        self._calcular_coeficientes()
    
    def _calcular_coeficientes(self):
        """Calcula coeficientes para o método de Adams."""
        alpha = self.alpha
        
        # Coeficientes do preditor
        self.a = lambda j, k: (
            (k**(alpha + 1) - (k - alpha) * (k + 1)**alpha) / 
            (funcao_gamma(alpha + 2))
        ) if j == 0 else (
            ((k - j + 2)**(alpha + 1) + (k - j)**(alpha + 1) - 
             2 * (k - j + 1)**(alpha + 1)) / funcao_gamma(alpha + 2)
        )
        
        # Coeficientes do corretor
        self.b = lambda j, k: (
            ((k + 1 - j)**alpha - (k - j)**alpha) / funcao_gamma(alpha + 1)
        )
    
    def resolver(
        self,
        funcao_f: Callable,
        tempo_final: float,
        n_passos: int
    ) -> ResultadoEDFracionaria:
        """
        Resolve a EDF usando predictor-corrector.
        
        Args:
            funcao_f: Função f(t, y)
            tempo_final: T final
            n_passos: Número de passos
            
        Returns:
            ResultadoEDFracionaria
        """
        alpha = self.alpha
        h = tempo_final / n_passos
        
        tempo = np.linspace(0, tempo_final, n_passos + 1)
        y = np.zeros(n_passos + 1)
        
        # Condição inicial
        y[0] = self.y0[0]
        
        # Armazenar valores de f
        f_vals = np.zeros(n_passos + 1)
        f_vals[0] = funcao_f(0, y[0])
        
        # Coeficientes de Grünwald-Letnikov
        coefs = self._coeficientes_gl(n_passos + 1)
        
        for k in range(1, n_passos + 1):
            # Parte da memória
            soma_memoria = sum(coefs[j] * y[k - j] for j in range(1, k + 1))
            
            # Preditor (Adams-Bashforth)
            soma_predictor = sum(
                self.b(j, k - 1) * f_vals[j] for j in range(k)
            )
            y_pred = (h ** alpha) * soma_predictor - (h ** alpha) * soma_memoria
            
            # Adicionar termos iniciais
            for i in range(self.n_ceil):
                if i < len(self.y0):
                    y_pred += self.y0[i] * tempo[k]**i / np.math.factorial(i)
            
            # Corretor (Adams-Moulton)
            y_corr = y_pred + (h ** alpha) / funcao_gamma(alpha + 2) * funcao_f(tempo[k], y_pred)
            
            y[k] = y_corr
            f_vals[k] = funcao_f(tempo[k], y[k])
        
        return ResultadoEDFracionaria(
            tempo=tempo,
            solucao=y,
            ordem=alpha,
            metodo='Adams-Bashforth-Moulton'
        )
    
    def _coeficientes_gl(self, n: int) -> np.ndarray:
        """Coeficientes de Grünwald-Letnikov."""
        alpha = self.alpha
        coefs = np.zeros(n)
        coefs[0] = 1.0
        
        for j in range(1, n):
            coefs[j] = coefs[j-1] * (1 - (alpha + 1) / j)
        
        return coefs


class SolucionadorEDFLinear:
    """
    Solucionador Analítico para EDFs Lineares
    ==========================================
    
    Resolve:
        D^α y + λy = f(t)
        
    Solução geral:
        y(t) = y₀ E_α(-λt^α) + ∫₀ᵗ (t-s)^{α-1} E_{α,α}(-λ(t-s)^α) f(s) ds
    """
    
    def __init__(self, ordem: float, lambda_param: float):
        """
        Inicializa o solucionador linear.
        
        Args:
            ordem: Ordem α
            lambda_param: Parâmetro λ
        """
        self.alpha = ordem
        self.lambd = lambda_param
        self.E_alpha = FuncaoMittagLeffler(ordem, 1.0)
        self.E_alpha_alpha = FuncaoMittagLeffler(ordem, ordem)
    
    def solucao_homogenea(
        self,
        y0: float,
        vetor_tempo: np.ndarray
    ) -> np.ndarray:
        """
        Solução da EDF homogênea D^α y + λy = 0.
        
        y(t) = y₀ * E_α(-λt^α)
        """
        alpha = self.alpha
        lambd = self.lambd
        
        z = -lambd * vetor_tempo ** alpha
        return y0 * self.E_alpha.avaliar_array(z)
    
    def resposta_impulso(
        self,
        vetor_tempo: np.ndarray
    ) -> np.ndarray:
        """
        Função de Green (resposta impulsiva).
        
        G(t) = t^{α-1} * E_{α,α}(-λt^α)
        """
        alpha = self.alpha
        lambd = self.lambd
        
        G = np.zeros_like(vetor_tempo)
        
        for i, t in enumerate(vetor_tempo):
            if t > 0:
                z = -lambd * t ** alpha
                G[i] = t ** (alpha - 1) * self.E_alpha_alpha.avaliar(z)
        
        return G


# =============================================================================
# FUNÇÕES UTILITÁRIAS
# =============================================================================

def funcao_wright(z: float, alpha: float, beta: float, n_termos: int = 100) -> float:
    """
    Função de Wright W_{α,β}(z).
    
    W_{α,β}(z) = Σₖ z^k / (k! * Γ(αk + β))
    
    Relacionada à Mittag-Leffler por:
    E_{α,β}(z) = Σ z^k/Γ(αk+β) = ML
    W_{α,β}(z) = Σ z^k/(k!*Γ(αk+β)) = Wright
    """
    resultado = 0.0
    fatorial = 1.0
    
    for k in range(n_termos):
        if k > 0:
            fatorial *= k
        
        termo = (z ** k) / (fatorial * funcao_gamma(alpha * k + beta))
        resultado += termo
        
        if abs(termo) < 1e-16:
            break
    
    return resultado


def funcao_mainardi(z: float, alpha: float, n_termos: int = 100) -> float:
    """
    Função de Mainardi M_α(z).
    
    M_α(z) = W_{-α, 1-α}(-z)
    
    Fundamental para a difusão subdifusiva.
    """
    return funcao_wright(-z, -alpha, 1 - alpha, n_termos)


def transformada_laplace_mittag_leffler(s: complex, alpha: float, beta: float = 1.0) -> complex:
    """
    Transformada de Laplace da função de Mittag-Leffler.
    
    L{t^{β-1} E_{α,β}(±λt^α)} = s^{α-β} / (s^α ∓ λ)
    
    Args:
        s: Variável de Laplace
        alpha: Parâmetro α
        beta: Parâmetro β
        
    Returns:
        Valor da transformada
    """
    return s ** (alpha - beta) / (s ** alpha)


def relaxacao_fracionaria(
    tempo: np.ndarray,
    tau: float,
    alpha: float
) -> np.ndarray:
    """
    Função de relaxação fracionária.
    
    y(t) = E_α(-(t/τ)^α)
    
    Generalização do decaimento exponencial para α = 1.
    """
    E = FuncaoMittagLeffler(alpha, 1.0)
    z = -(tempo / tau) ** alpha
    return E.avaliar_array(z)
