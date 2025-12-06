"""
Módulo de Configurações do Sistema SWEDP
=========================================

Constantes, parâmetros padrão e configuração de precisão numérica.

Autor: Luiz Tiago Wilcke
"""

from decimal import Decimal, getcontext
from dataclasses import dataclass, field
from typing import Dict, Any, List, Tuple
import numpy as np

# Configurar precisão decimal para 50 dígitos (garante 16 dígitos nos resultados)
getcontext().prec = 50

# =============================================================================
# CONSTANTES FUNDAMENTAIS
# =============================================================================

PRECISAO_DECIMAL = 16  # Número de dígitos significativos nos resultados
PRECISAO_INTERNA = 50  # Precisão interna para cálculos

# Constantes matemáticas de alta precisão
PI_ALTA_PRECISAO = Decimal('3.14159265358979323846264338327950288419716939937510')
E_ALTA_PRECISAO = Decimal('2.71828182845904523536028747135266249775724709369995')
RAIZ_2_ALTA_PRECISAO = Decimal('1.41421356237309504880168872420969807856967187537694')

# =============================================================================
# PARÂMETROS POPULACIONAIS PADRÃO
# =============================================================================

@dataclass
class ParametrosPopulacionais:
    """Classe para armazenar parâmetros de modelos populacionais."""
    
    # Parâmetros básicos
    populacao_inicial: float = 1000.0
    capacidade_suporte: float = 100000.0
    taxa_crescimento: float = 0.03
    
    # Parâmetros estocásticos
    volatilidade: float = 0.05
    intensidade_saltos: float = 0.1
    tamanho_medio_salto: float = 0.02
    
    # Parâmetros fracionários
    ordem_fracionaria_alpha: float = 0.95
    ordem_fracionaria_beta: float = 0.85
    ordem_fracionaria_gamma: float = 0.75
    
    # Parâmetros de memória
    tempo_memoria: float = 10.0
    taxa_decaimento_memoria: float = 0.1
    
    # Parâmetros do efeito Allee
    limiar_allee: float = 100.0
    forca_allee: float = 0.01
    
    # Parâmetros espaciais
    coeficiente_difusao: float = 0.1
    tamanho_dominio: float = 100.0
    
    # Parâmetros de mortalidade
    taxa_mortalidade_natural: float = 0.01
    taxa_mortalidade_densidade: float = 0.0001
    
    # Parâmetros de predação (tipo Holling II)
    taxa_predacao: float = 0.02
    constante_meia_saturacao: float = 500.0
    
    def to_dict(self) -> Dict[str, float]:
        """Converte parâmetros para dicionário."""
        return {
            'P0': self.populacao_inicial,
            'K': self.capacidade_suporte,
            'r': self.taxa_crescimento,
            'sigma': self.volatilidade,
            'lambda_salto': self.intensidade_saltos,
            'mu_salto': self.tamanho_medio_salto,
            'alpha': self.ordem_fracionaria_alpha,
            'beta': self.ordem_fracionaria_beta,
            'gamma': self.ordem_fracionaria_gamma,
            'tau_mem': self.tempo_memoria,
            'delta_mem': self.taxa_decaimento_memoria,
            'A': self.limiar_allee,
            'omega': self.forca_allee,
            'D': self.coeficiente_difusao,
            'L': self.tamanho_dominio,
            'd': self.taxa_mortalidade_natural,
            'mu_dens': self.taxa_mortalidade_densidade,
            'm': self.taxa_predacao,
            'h': self.constante_meia_saturacao
        }


@dataclass
class ConfiguracaoSimulacao:
    """Configurações para simulação numérica."""
    
    # Tempo
    tempo_inicial: float = 0.0
    tempo_final: float = 100.0
    passo_tempo: float = 0.01
    
    # Tolerâncias numéricas
    tolerancia_absoluta: float = 1e-12
    tolerancia_relativa: float = 1e-10
    
    # Monte Carlo
    numero_simulacoes: int = 1000
    semente_aleatoria: int = 42
    
    # Métodos numéricos
    metodo_ode: str = 'DOP853'  # Método de alta ordem
    metodo_sde: str = 'milstein'
    
    # Análise de sensibilidade
    numero_amostras_sensibilidade: int = 1024
    
    # Discretização espacial
    numero_pontos_espaciais: int = 100
    
    # Derivada fracionária
    numero_termos_memoria: int = 1000
    
    def obter_vetor_tempo(self) -> np.ndarray:
        """Retorna vetor de tempo para simulação."""
        return np.arange(
            self.tempo_inicial, 
            self.tempo_final + self.passo_tempo, 
            self.passo_tempo
        )
    
    def obter_numero_passos(self) -> int:
        """Retorna número de passos temporais."""
        return int((self.tempo_final - self.tempo_inicial) / self.passo_tempo)


@dataclass
class ConfiguracaoVisualizacao:
    """Configurações para visualização de resultados."""
    
    # Figura
    largura_figura: float = 14.0
    altura_figura: float = 10.0
    dpi: int = 150
    
    # Cores
    paleta_cores: List[str] = field(default_factory=lambda: [
        '#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', 
        '#9467bd', '#8c564b', '#e377c2', '#7f7f7f',
        '#bcbd22', '#17becf'
    ])
    
    # Estilo
    estilo_linha: str = '-'
    largura_linha: float = 2.0
    tamanho_marcador: float = 4.0
    
    # Fontes
    tamanho_titulo: int = 16
    tamanho_rotulo: int = 14
    tamanho_legenda: int = 12
    tamanho_tick: int = 11
    
    # Grid
    mostrar_grid: bool = True
    alpha_grid: float = 0.3
    
    # Diretório de saída
    diretorio_graficos: str = 'graficos'
    formato_saida: str = 'png'


@dataclass
class ConfiguracaoPDF:
    """Configurações para geração do documento PDF."""
    
    titulo: str = "Equações Diferenciais Avançadas para Crescimento Populacional"
    autor: str = "Luiz Tiago Wilcke"
    
    # Margens (em pontos)
    margem_esquerda: float = 72.0
    margem_direita: float = 72.0
    margem_superior: float = 72.0
    margem_inferior: float = 72.0
    
    # Fontes
    fonte_titulo: str = "Helvetica-Bold"
    fonte_texto: str = "Helvetica"
    tamanho_fonte_titulo: int = 24
    tamanho_fonte_secao: int = 16
    tamanho_fonte_texto: int = 12
    
    # Arquivo de saída
    arquivo_saida: str = "documentos/teoria_matematica_wilcke.pdf"


# =============================================================================
# CONFIGURAÇÕES GLOBAIS
# =============================================================================

# Instâncias padrão
PARAMETROS_PADRAO = ParametrosPopulacionais()
CONFIG_SIMULACAO = ConfiguracaoSimulacao()
CONFIG_VISUALIZACAO = ConfiguracaoVisualizacao()
CONFIG_PDF = ConfiguracaoPDF()

# Limites para validação de parâmetros
LIMITES_PARAMETROS = {
    'populacao_inicial': (0.0, 1e12),
    'capacidade_suporte': (1.0, 1e15),
    'taxa_crescimento': (-1.0, 2.0),
    'volatilidade': (0.0, 1.0),
    'ordem_fracionaria': (0.0, 2.0),
}

# Configuração de métodos disponíveis
METODOS_ODE = ['RK45', 'RK23', 'DOP853', 'Radau', 'BDF', 'LSODA']
METODOS_SDE = ['euler_maruyama', 'milstein', 'heun']

# Modelos disponíveis
MODELOS_CLASSICOS = ['malthusiano', 'logistico', 'gompertz', 'allee']
MODELOS_WILCKE = [
    'wilcke_estocastico_levy',
    'wilcke_memoria',
    'wilcke_fracionario',
    'wilcke_acoplado_espacial'
]


def formatar_numero_alta_precisao(valor: float, digitos: int = PRECISAO_DECIMAL) -> str:
    """
    Formata número com precisão especificada.
    
    Args:
        valor: Valor numérico a formatar
        digitos: Número de dígitos significativos
        
    Returns:
        String formatada com o número
    """
    if np.isnan(valor) or np.isinf(valor):
        return str(valor)
    
    formato = f"{{:.{digitos}e}}"
    return formato.format(valor)


def validar_parametros(parametros: ParametrosPopulacionais) -> Tuple[bool, List[str]]:
    """
    Valida parâmetros do modelo.
    
    Args:
        parametros: Instância de ParametrosPopulacionais
        
    Returns:
        Tupla (válido, lista de erros)
    """
    erros = []
    
    if parametros.populacao_inicial <= 0:
        erros.append("População inicial deve ser positiva")
    
    if parametros.capacidade_suporte <= 0:
        erros.append("Capacidade de suporte deve ser positiva")
    
    if parametros.volatilidade < 0:
        erros.append("Volatilidade não pode ser negativa")
    
    if not 0 < parametros.ordem_fracionaria_alpha <= 2:
        erros.append("Ordem fracionária alpha deve estar em (0, 2]")
    
    return len(erros) == 0, erros
