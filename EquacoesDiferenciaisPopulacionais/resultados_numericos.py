"""
Módulo de Resultados Numéricos
===============================

Formatação e exportação de resultados numéricos com alta precisão (16 dígitos).

Autor: Luiz Tiago Wilcke
"""

import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
from decimal import Decimal, getcontext
import json
import csv
from datetime import datetime

# Configurar precisão alta
getcontext().prec = 50


@dataclass
class ResultadoNumerico:
    """Container para resultado numérico de alta precisão."""
    nome: str
    valor: float
    valor_formatado: str
    unidade: Optional[str] = None
    incerteza: Optional[float] = None


class FormatadorAltaPrecisao:
    """
    Formatador de Números com Alta Precisão
    ========================================
    
    Fornece formatação consistente para resultados numéricos
    com até 16 dígitos significativos.
    """
    
    def __init__(self, precisao: int = 16):
        """
        Inicializa formatador.
        
        Args:
            precisao: Número de dígitos significativos
        """
        self.precisao = precisao
    
    def formatar_cientifico(self, valor: float) -> str:
        """
        Formata número em notação científica.
        
        Args:
            valor: Número a formatar
            
        Returns:
            String formatada
        """
        if np.isnan(valor) or np.isinf(valor):
            return str(valor)
        
        return f"{valor:.{self.precisao}e}"
    
    def formatar_decimal(self, valor: float, casas: int = None) -> str:
        """
        Formata número em notação decimal.
        
        Args:
            valor: Número a formatar
            casas: Casas decimais (se None, usa precisão)
            
        Returns:
            String formatada
        """
        if np.isnan(valor) or np.isinf(valor):
            return str(valor)
        
        casas = casas or self.precisao
        
        # Usar Decimal para alta precisão
        d = Decimal(str(valor))
        return f"{d:.{casas}f}"
    
    def formatar_com_incerteza(
        self,
        valor: float,
        incerteza: float,
        formato: str = 'parenteses'
    ) -> str:
        """
        Formata valor com incerteza.
        
        Formatos:
        - 'parenteses': 1.2345(67) onde 67 é a incerteza
        - 'pm': 1.2345 ± 0.0067
        
        Args:
            valor: Valor central
            incerteza: Incerteza
            formato: Tipo de formatação
            
        Returns:
            String formatada
        """
        if incerteza == 0:
            return self.formatar_cientifico(valor)
        
        # Determinar número de dígitos significativos na incerteza
        if incerteza > 0:
            exp_incerteza = int(np.floor(np.log10(incerteza)))
        else:
            exp_incerteza = 0
        
        if formato == 'parenteses':
            # Formato padrão científico
            casas = -exp_incerteza + 1
            valor_fmt = f"{valor:.{max(0, casas)}f}"
            inc_fmt = f"{incerteza * 10**casas:.0f}"
            return f"{valor_fmt}({inc_fmt})"
        
        else:  # 'pm'
            return f"{self.formatar_cientifico(valor)} ± {self.formatar_cientifico(incerteza)}"
    
    def formatar_tabela(
        self,
        dados: Dict[str, float],
        titulo: str = "Resultados Numéricos"
    ) -> str:
        """
        Formata dicionário de resultados como tabela.
        """
        linhas = [
            f"\n{'='*60}",
            f"  {titulo}",
            f"{'='*60}",
            f"  {'Parâmetro':<25} {'Valor':<30}",
            f"  {'-'*25} {'-'*30}"
        ]
        
        for nome, valor in dados.items():
            valor_fmt = self.formatar_cientifico(valor)
            linhas.append(f"  {nome:<25} {valor_fmt:<30}")
        
        linhas.append(f"{'='*60}\n")
        
        return '\n'.join(linhas)


class ExportadorResultados:
    """
    Exportador de Resultados em Múltiplos Formatos
    ===============================================
    """
    
    def __init__(self, formatador: FormatadorAltaPrecisao = None):
        """
        Inicializa exportador.
        
        Args:
            formatador: Instância de FormatadorAltaPrecisao
        """
        self.fmt = formatador or FormatadorAltaPrecisao()
    
    def exportar_csv(
        self,
        dados: Dict[str, np.ndarray],
        arquivo: str,
        cabecalhos: List[str] = None
    ):
        """
        Exporta dados para CSV.
        
        Args:
            dados: Dicionário {coluna: array}
            arquivo: Caminho do arquivo
            cabecalhos: Nomes das colunas
        """
        if cabecalhos is None:
            cabecalhos = list(dados.keys())
        
        # Preparar dados
        n_linhas = max(len(v) for v in dados.values())
        
        with open(arquivo, 'w', newline='') as f:
            writer = csv.writer(f)
            
            # Cabeçalho
            writer.writerow(cabecalhos)
            
            # Dados
            for i in range(n_linhas):
                linha = []
                for col in cabecalhos:
                    if col in dados and i < len(dados[col]):
                        valor = dados[col][i]
                        linha.append(self.fmt.formatar_cientifico(valor))
                    else:
                        linha.append('')
                writer.writerow(linha)
        
        print(f"Dados exportados para: {arquivo}")
    
    def exportar_json(
        self,
        dados: Dict[str, Any],
        arquivo: str,
        metadados: Dict = None
    ):
        """
        Exporta dados para JSON.
        
        Args:
            dados: Dicionário de dados
            arquivo: Caminho do arquivo
            metadados: Informações adicionais
        """
        saida = {
            'metadados': metadados or {},
            'timestamp': datetime.now().isoformat(),
            'precisao_digitos': self.fmt.precisao,
            'dados': {}
        }
        
        # Converter numpy arrays
        for chave, valor in dados.items():
            if isinstance(valor, np.ndarray):
                saida['dados'][chave] = [
                    self.fmt.formatar_cientifico(v) for v in valor.flatten()
                ]
            elif isinstance(valor, (float, int)):
                saida['dados'][chave] = self.fmt.formatar_cientifico(float(valor))
            else:
                saida['dados'][chave] = str(valor)
        
        with open(arquivo, 'w') as f:
            json.dump(saida, f, indent=2)
        
        print(f"Dados exportados para: {arquivo}")
    
    def exportar_latex(
        self,
        dados: Dict[str, float],
        arquivo: str,
        titulo: str = "Resultados"
    ):
        """
        Exporta tabela LaTeX.
        
        Args:
            dados: Dicionário de resultados
            arquivo: Caminho do arquivo
            titulo: Título da tabela
        """
        linhas = [
            r"\begin{table}[htbp]",
            r"\centering",
            f"\\caption{{{titulo}}}",
            r"\begin{tabular}{lc}",
            r"\toprule",
            r"Parâmetro & Valor \\",
            r"\midrule"
        ]
        
        for nome, valor in dados.items():
            valor_fmt = self.fmt.formatar_cientifico(valor)
            # Converter para notação LaTeX
            if 'e' in valor_fmt:
                mantissa, expoente = valor_fmt.split('e')
                valor_latex = f"${mantissa} \\times 10^{{{int(expoente)}}}$"
            else:
                valor_latex = f"${valor_fmt}$"
            
            linhas.append(f"{nome} & {valor_latex} \\\\")
        
        linhas.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}"
        ])
        
        with open(arquivo, 'w') as f:
            f.write('\n'.join(linhas))
        
        print(f"Tabela LaTeX exportada para: {arquivo}")


class RelatorioResultados:
    """
    Gerador de Relatórios de Resultados
    =====================================
    """
    
    def __init__(
        self,
        titulo: str = "Relatório de Resultados",
        autor: str = "Luiz Tiago Wilcke"
    ):
        """
        Inicializa gerador de relatório.
        """
        self.titulo = titulo
        self.autor = autor
        self.fmt = FormatadorAltaPrecisao()
        self.secoes = []
    
    def adicionar_secao(
        self,
        titulo: str,
        conteudo: str,
        dados: Dict[str, float] = None
    ):
        """
        Adiciona seção ao relatório.
        """
        secao = {
            'titulo': titulo,
            'conteudo': conteudo,
            'dados': dados
        }
        self.secoes.append(secao)
    
    def adicionar_parametros(
        self,
        parametros: Dict[str, float],
        titulo: str = "Parâmetros do Modelo"
    ):
        """
        Adiciona seção de parâmetros.
        """
        linhas = []
        for nome, valor in parametros.items():
            linhas.append(f"• {nome}: {self.fmt.formatar_cientifico(valor)}")
        
        self.adicionar_secao(titulo, '\n'.join(linhas))
    
    def adicionar_estatisticas(
        self,
        estatisticas: Dict[str, float],
        titulo: str = "Estatísticas Descritivas"
    ):
        """
        Adiciona seção de estatísticas.
        """
        self.adicionar_secao(titulo, "", estatisticas)
    
    def gerar_texto(self) -> str:
        """
        Gera relatório em texto.
        """
        linhas = [
            "=" * 70,
            f"  {self.titulo}",
            f"  Autor: {self.autor}",
            f"  Data: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            "=" * 70,
            ""
        ]
        
        for secao in self.secoes:
            linhas.append(f"\n## {secao['titulo']}")
            linhas.append("-" * 40)
            
            if secao['conteudo']:
                linhas.append(secao['conteudo'])
            
            if secao['dados']:
                for nome, valor in secao['dados'].items():
                    valor_fmt = self.fmt.formatar_cientifico(valor)
                    linhas.append(f"  {nome}: {valor_fmt}")
            
            linhas.append("")
        
        linhas.append("=" * 70)
        
        return '\n'.join(linhas)
    
    def salvar(self, arquivo: str):
        """
        Salva relatório em arquivo.
        """
        with open(arquivo, 'w') as f:
            f.write(self.gerar_texto())
        
        print(f"Relatório salvo em: {arquivo}")


class CalculadoraEstatisticas:
    """
    Calculadora de Estatísticas com Alta Precisão
    ==============================================
    """
    
    def __init__(self):
        self.fmt = FormatadorAltaPrecisao()
    
    def calcular_estatisticas_basicas(
        self,
        dados: np.ndarray
    ) -> Dict[str, float]:
        """
        Calcula estatísticas descritivas básicas.
        """
        return {
            'n_amostras': len(dados),
            'media': np.mean(dados),
            'mediana': np.median(dados),
            'desvio_padrao': np.std(dados),
            'variancia': np.var(dados),
            'minimo': np.min(dados),
            'maximo': np.max(dados),
            'amplitude': np.max(dados) - np.min(dados),
            'coef_variacao': np.std(dados) / np.mean(dados) if np.mean(dados) != 0 else 0,
            'erro_padrao': np.std(dados) / np.sqrt(len(dados))
        }
    
    def calcular_percentis(
        self,
        dados: np.ndarray,
        percentis: List[int] = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    ) -> Dict[str, float]:
        """
        Calcula percentis dos dados.
        """
        return {
            f'percentil_{p}': np.percentile(dados, p)
            for p in percentis
        }
    
    def calcular_momentos(
        self,
        dados: np.ndarray
    ) -> Dict[str, float]:
        """
        Calcula momentos estatísticos.
        """
        from scipy import stats
        
        return {
            'momento_1_media': np.mean(dados),
            'momento_2_variancia': np.var(dados),
            'momento_3_skewness': stats.skew(dados),
            'momento_4_kurtosis': stats.kurtosis(dados)
        }
    
    def formatar_resultados(
        self,
        estatisticas: Dict[str, float]
    ) -> str:
        """
        Formata estatísticas para exibição.
        """
        return self.fmt.formatar_tabela(estatisticas)


# =============================================================================
# FUNÇÕES DE CONVENIÊNCIA
# =============================================================================

def formatar_numero(valor: float, precisao: int = 16) -> str:
    """
    Formata número com precisão especificada.
    """
    fmt = FormatadorAltaPrecisao(precisao)
    return fmt.formatar_cientifico(valor)


def exportar_resultados(
    dados: Dict[str, np.ndarray],
    arquivo_base: str,
    formatos: List[str] = ['csv', 'json']
):
    """
    Exporta resultados em múltiplos formatos.
    """
    exportador = ExportadorResultados()
    
    for formato in formatos:
        arquivo = f"{arquivo_base}.{formato}"
        
        if formato == 'csv':
            exportador.exportar_csv(dados, arquivo)
        elif formato == 'json':
            exportador.exportar_json(dados, arquivo)


def gerar_relatorio_completo(
    parametros: Dict[str, float],
    resultados: Dict[str, float],
    estatisticas: Dict[str, float],
    arquivo: str = "relatorio_resultados.txt"
):
    """
    Gera relatório completo de resultados.
    """
    relatorio = RelatorioResultados()
    
    relatorio.adicionar_parametros(parametros)
    relatorio.adicionar_secao("Resultados Principais", "", resultados)
    relatorio.adicionar_estatisticas(estatisticas)
    
    relatorio.salvar(arquivo)
