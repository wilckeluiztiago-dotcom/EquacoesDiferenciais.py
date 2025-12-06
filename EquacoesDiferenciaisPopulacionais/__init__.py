"""
Sistema Wilcke de Equações Diferenciais Populacionais (SWEDP)
==============================================================

Sistema avançado para modelagem de crescimento populacional utilizando
equações diferenciais inovadoras, incluindo modelos estocásticos e fracionários.

Autor: Luiz Tiago Wilcke
Versão: 1.0.0
"""

__author__ = "Luiz Tiago Wilcke"
__version__ = "1.0.0"
__license__ = "MIT"

from . import configuracoes
from . import equacoes_classicas
from . import equacoes_wilcke
from . import equacoes_estocasticas
from . import derivadas_fracionarias
from . import solucionadores_numericos
from . import analise_estatistica
from . import estimacao_parametros
from . import analise_sensibilidade
from . import simulador_monte_carlo
from . import visualizacao
from . import resultados_numericos
from . import gerador_pdf
from . import validacao
