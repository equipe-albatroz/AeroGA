# AeroGA — Optimization Hub (Equipe Albatroz)

**Algoritmo Genético customizado e Hub Gráfico de Otimização (PyQt6 + PyQtGraph) desenvolvido para projetos de AeroDesign da Equipe Albatroz.**

---

## 1. Instalação & Início Rápido

### Instalação pelo `pyproject.toml`

Clone o repositório, crie e ative um ambiente virtual Python (`>= 3.10`) na pasta do projeto:

```powershell
git clone https://github.com/equipe-albatroz/AeroGA.git
cd AeroGA
python -m venv env
.\env\Scripts\activate
```

Em seguida, instale o pacote e todas as dependências declaradas no `pyproject.toml`:

- **Modo editável (recomendado para desenvolvimento e uso como biblioteca interna em outros scripts)**:
  ```powershell
  pip install -e .
  ```
  *(Para incluir também as ferramentas de teste e empacotamento — `pytest`, `pytest-qt` e `pyinstaller` — use `pip install -e ".[dev]"`.)*

- **Instalação padrão pelo `pyproject.toml` (instala o pacote e todas as dependências sem vínculo editável)**:
  ```powershell
  pip install .
  # Ou incluindo dependências de desenvolvimento (pytest + pyinstaller):
  pip install ".[dev]"
  ```

- **Usando o AeroGA como biblioteca dentro de outro projeto/venv**:
  ```powershell
  # Com o ambiente virtual do seu outro projeto ativado:
  pip install -e C:\caminho\para\AeroGA
  ```

### Executando pelo Python

```powershell
# Iniciar a interface gráfica (Hub de Otimização)
.\env\Scripts\python.exe run_gui.py
# (Ou diretamente pelo comando registrado após pip install: aeroga-hub)

# Executar toda a suíte de testes automatizados (pytest)
.\env\Scripts\python.exe -m pytest -v
```

### Gerando o Executável e Instalador Windows (`.exe`)

```powershell
# Build padrão (--onedir): gera dist\AeroGA_Hub\AeroGA_Hub.exe (abertura mais rápida)
.\build.bat

# Build em arquivo único (--onefile): gera dist\AeroGA_Hub.exe
.\build.bat --onefile

# Criar instalador comercial Windows (sem permissão de Admin, instala em %LOCALAPPDATA% + atalho na Área de Trabalho)
.\create_installer.bat

# Forçar rebuild do --onedir antes de gerar o instalador
.\create_installer.bat --rebuild
```

---

## 2. Guia da Interface Gráfica

A navegação é feita pelo **menu lateral** à esquerda, dividido em quatro abas:

### Aba 1 — Configuração & Hub
1. **Projeto & Função Objetivo (Fitness)**:
   - Selecione qualquer arquivo `.py` no computador (por padrão o Hub já abre com `fitness.py` carregado para testes imediatos).
   - O Hub inspeciona o arquivo automaticamente via AST e lista todas as funções públicas no seletor **Função Objetivo**, exibindo assinatura e docstring.
   - Use **↻ Recarregar** sempre que editar o código da sua função externa, sem precisar fechar o programa.
   - Clique em **🧪 Testar (Dry Run)** para avaliar 1 indivíduo no ponto médio dos limites: isso valida o retorno numérico, verifica imports/arquivos e estima o tempo total da otimização antes de iniciá-la.
2. **Variáveis de Projeto (Domínio de Busca)**:
   - Edite nome, tipo (`float` contínuo ou `int` discreto), limite inferior (`lb`) e limite superior (`ub`).
   - Utilize os **Presets** integrados (*Albatroz Micro 13 vars*, *Albatroz Regular 20 vars*, *Aero Wing Demo*, *Benchmarks*) ou importe limites direto de arquivos `.csv` / `.xlsx`.
3. **Parâmetros do Algoritmo Genético**:
   - Configure população, gerações, direção (**Minimizar** ou **Maximizar**), operadores, elitismo, controle adaptativo online, penalidades, precisão da classe (`Micro`/`default` = 4 casas; `Regular` = 6 casas), paralelismo e **Seed fixa** para reprodutibilidade.
4. **Perfis de Configuração (`.json`)**:
   - Salve e carregue todo o setup (projeto externo, função, variáveis e parâmetros do GA) em arquivos `.json` reutilizáveis.

### Aba 2 — Monitoramento Live
- **KPI Cards em tempo real**: Geração atual, Melhor Fitness Global, Melhor Score, Fitness Médio (indivíduos válidos), Diversidade e Tempo decorrido / ETA.
- **Gráficos PyQtGraph ao vivo**:
  - **Melhor Fitness vs. Geração** (com opção de sobrepor o Fitness Médio e alternar escala **Log Y**).
  - **Fitness Médio da População (Válidos) vs. Geração**.
  - **Diversidade da População vs. Geração** (com curva de **Diversidade Esperada** sobreposta).
- **Controles seguros**: **Pausar / Retomar** a qualquer momento e **Parar** de forma graciosa (conclui a geração atual e mantém todos os dados já calculados disponíveis para análise).
- **Console de Logs**: acompanha cada geração, tempos e alertas em tempo real.

### Aba 3 — Resultados & Análise
- **Banner do Melhor Indivíduo**: exibe fitness, score, taxa de indivíduos válidos e botão **📋 Copiar Vetor X** para colar direto no CAD/planilha/simulador.
- **Importar XLSX/CSV**: permite abrir resultados de otimizações antigas (`Results_*.xlsx` ou `.csv`) sem precisar rodar novamente.
- **Tabela de Resultados**: tabela de alta performance com ordenação numérica por coluna e filtros por validade (*Todos*, *Apenas Válidos*, *Apenas Penalizados*) e faixa de gerações.
- **Estúdio de Gráficos (PyQtGraph)**:
  - **Scatter (Dispersão)**: escolha Eixo X, Eixo Y, Cor por Z (com barra de cores) e destaque do melhor indivíduo (`★`).
  - **Boxplot**: dispersão das variáveis selecionadas em escala normalizada `[0, 1]` ou escala real.
  - **Histograma**: distribuição com nº de bins ajustável, curva **KDE** e linhas de Média e Mediana.
  - **Parallel Coordinates (Curvas Paralelas)**: curvas coloridas por Fitness/Score/Geração, slider de opacidade, filtro **Top-K% melhores** e destaque da trajetória do Melhor Indivíduo.
  - **Análise de Sensibilidade (OAT)**: varia cada variável individualmente de `lb` a `ub` em torno do melhor indivíduo para medir o impacto de cada parâmetro de projeto.
- **Exportação**:
  - Dados em **Excel (`.xlsx`)**, **CSV (`.csv`)** e **JSON (`.json`)**.
  - Imagens em **PNG** (resolução configurável), **SVG (vetorial)** e **JPG**, com opção **Fundo Branco (Modo Relatório SAE)** para colar direto em relatórios técnicos.

### Aba 4 — Manual
- Exibe este manual diretamente dentro do Hub (inclusive no `.exe` offline), com busca rápida no texto e controle de zoom de fonte.

---

## 3. Como Conectar Projetos Externos (MDO / Outras Pastas)

O AeroGA Hub foi projetado para otimizar funções objetivo que vivem em **outros repositórios e pastas fora do AeroGA**:

1. **Arquivo Python (`.py`)**: aponte para o script que contém sua função objetivo.
2. **Pasta Raiz do Projeto**: preenchida automaticamente com a pasta do arquivo, mas pode ser alterada para a raiz do seu projeto externo. Essa pasta é adicionada ao `sys.path` e usada como diretório de trabalho (`cwd`) durante a avaliação — permitindo que imports internos (`from aerodinamica.asa import ...`) e leituras de arquivos relativos (`open("polares/clarky.dat")`) funcionem normalmente.
3. **`venv` / `site-packages` Externo (opcional)**: caso você esteja rodando o **executável `.exe`** e o seu projeto externo utilize bibliotecas que não vêm empacotadas no AeroGA, basta selecionar a pasta do ambiente virtual (ou `site-packages`) do projeto externo.
4. **Paralelismo**:
   - **Threads** *(recomendado)*: seguro para projetos externos carregados dinamicamente e 100% compatível com o `.exe` PyInstaller.
   - **Sequencial**: ideal para depuração ou funções que não são thread-safe (ex.: chamadas externas a executáveis compartilhando arquivos temporários).
   - **Processos**: multiprocessamento via `joblib` (com fallback automático para threads no executável congelado).

---

## 4. Formato da Função Objetivo & Benchmarks (`fitness.py`)

Toda função objetivo deve receber uma lista/sequência `x` contendo os valores das variáveis de projeto na mesma ordem configurada na tabela de variáveis e retornar um número (`float`):

```python
def minha_funcao_mdo(x):
    corda_raiz, envergadura, perfil_idx = x[0], x[1], x[2]
    # ... cálculo aerodinâmico / estrutural / desempenho ...
    if violou_restricao:
        return 1000.0  # Valor listado em "Penalidades"
    return 1.0 / pontuacao_voo
```

- **Variáveis Inteiras vs. Contínuas**: na interface, selecione o tipo `int` ou `float` na tabela. Via código Python, passe bounds inteiros (`[0, 5]`) para inteiros e floats (`[0.0, 5.0]`) para contínuos.
- **Direção e Score**: no modo **Minimizar** (padrão), menor fitness é melhor e `Score = 1 / fitness`. No modo **Maximizar**, maior fitness é melhor e `Score = fitness`.

### Funções incluídas em `fitness.py`
| Função | Característica | Domínio sugerido | Ótimo global |
| :--- | :--- | :--- | :--- |
| `sphere` | Unimodal, convexa | `[-5.12, 5.12]` | `f(0, ..., 0) = 0` |
| `rastrigin` | Altamente multimodal | `[-5.12, 5.12]` | `f(0, ..., 0) = 0` |
| `rosenbrock` | Vale parabólico estreito | `[-2.048, 2.048]` | `f(1, ..., 1) = 0` |
| `ackley` | Platô externo com funil central | `[-5.0, 5.0]` | `f(0, ..., 0) = 0` |
| `griewank` | Múltiplos mínimos locais regulares | `[-10.0, 10.0]` | `f(0, ..., 0) = 0` |
| `schwefel` | Multimodal enganosa | `[-500, 500]` | `f(420.97, ...) ≈ 0` |
| `aero_wing_demo` | Exemplo AeroDesign (5 variáveis com restrições de AR e área alar) | Preset *Aero Wing Demo* | Penalidade `1000` se inviável |

---

## 5. Operadores e Controle Adaptativo do Algoritmo Genético

- **Seleção (`selection`)**:
  - `tournament`: sorteia indivíduos e vence o melhor (ótimo equilíbrio entre pressão seletiva e diversidade).
  - `rank`: probabilidade proporcional ao ranking ordenado da população.
  - `roulette`: seleção proporcional ao fitness deslocado positivamente (suporta valores positivos, nulos e negativos).
- **Crossover (`crossover`)**:
  - `1-point` / `2-point`: recombinação por 1 ou 2 pontos de corte nos genes normalizados.
  - `SBX`: Simulated Binary Crossover (Deb et al.), ideal para variáveis reais.
  - `arithmetic`: combinação linear entre os pais.
- **Mutação (`mutation`)**:
  - `polynomial`: mutação polinomial controlada pelo índice de distribuição `eta`.
  - `gaussian`: perturbação gaussiana controlada pelo desvio padrão `std_dev`.
- **Elitismo (`elite`, `elite_count`)**:
  - `local`: preserva os melhores indivíduos válidos da geração atual.
  - `global`: mantém o hall da fama com os melhores indivíduos válidos de toda a execução.
- **Controle Online (`Online_control`, `control_func`)**:
  - Ajusta dinamicamente a probabilidade de mutação (decrescendo logaritmicamente ao longo das gerações) e os parâmetros `std_dev` / `eta` comparando a diversidade atual da população com a curva esperada (`inverse_sigmoidal`, `sigmoidal` ou `linear`).
  - Soluções penalizadas são registradas na lista Tabu para desencorajar reavaliação de regiões inviáveis.

---

## 6. Uso como Biblioteca Python

```python
from AeroGA import optimize
from AeroGA.Utilities.PostProcessing import export_results, sensibility
from fitness import rastrigin

out = optimize(
    selection="tournament",
    crossover="1-point",
    mutation="polynomial",
    n_threads=-1,
    min_values=[-5.12, -5.12, -5.12],
    max_values=[5.12, 5.12, 5.12],
    population_size=50,
    num_generations=50,
    var_names=["x1", "x2", "x3"],
    classe="default",               # "default" / "Micro" (4 casas) ou "Regular" (6 casas)
    elite="local",                  # "local" ou "global"
    elite_count=5,
    Online_control=True,
    control_func="inverse_sigmoidal",
    penalization_list=[1000],
    fitness_fn=rastrigin,
    objective="minimize",           # "minimize" ou "maximize"
    seed=42,
    parallel_backend="threads",     # "threads", "sequential" ou "processes"
    auto_export=False,
)

print("Melhor indivíduo:", out["best_global"])

# Exportar dados (xlsx, csv ou json)
export_results(out, "Results_AeroGA/meu_estudo.xlsx")

# Análise de sensibilidade em torno do melhor indivíduo
df_sens = sensibility(
    individual=out["best_global"]["ind"],
    fitness_fn=rastrigin,
    increment=0.5,
    min_values=[-5.12, -5.12, -5.12],
    max_values=[5.12, 5.12, 5.12],
    var_names=["x1", "x2", "x3"],
)
```

O dicionário `out` retornado contém:
- `history` / `history_valid`: histórico completo e apenas indivíduos válidos (`ind`, `ind_norm`, `gen`, `fit`, `score`).
- `best_individual`: melhor indivíduo e fitness por geração.
- `best_global`: resumo do melhor indivíduo global (`ind`, `fit`, `score`).
- `values_gen`: séries por geração (`gen`, `best_fit`, `avg_fit`, `metrics`, `expected_diversity`).

---

## 7. Estrutura do Projeto

```text
AeroGA/
├── assets/             # Logo White_Albatroz.png e ícone albatroz.ico
├── src/AeroGA/
│   ├── AeroGA.py       # Motor principal do Algoritmo Genético
│   ├── settings.py     # Logging thread-safe (console + GUI)
│   ├── Operators/      # Crossover, Evaluators, Metrics, Mutation, Population, Selection
│   ├── Utilities/      # Error, Validity, PostProcessing, paths, external_loader
│   └── GUI/            # Interface PyQt6 + PyQtGraph (pages, plots, widgets)
├── tests/              # Suíte completa pytest / pytest-qt
├── fitness.py          # Funções benchmark para seleção na interface
├── run_gui.py          # Ponto de entrada (Python e PyInstaller)
├── AeroGA.spec         # Especificação PyInstaller
├── build.bat           # Build automatizado do .exe (--onedir / --onefile)
├── create_installer.bat # Gera instalador comercial Windows (Inno Setup, sem Admin)
├── installer/          # Script Inno Setup (AeroGA_Setup.iss) e Setup gerado
├── pyproject.toml
└── README.md
```

---

## 8. Contato & Referências

- **Autor**: Krigor Rosa — <krigorsilva13@gmail.com> (Equipe Albatroz AeroDesign)
- GABRIEL, Paulo Henrique Ribeiro; DELBEM, Alexandre Cláudio Botazzo. *Fundamentos de algoritmos evolutivos*. 2008.
- VON ZUBEN, Fernando J. *Computação evolutiva: uma abordagem pragmática*. Anais da I JECOMP, v. 1, p. 25–45, 2000.
- HAMDAN, Mohammad. *The distribution index in polynomial mutation for evolutionary multiobjective optimisation algorithms: An experimental study*. IEEE ICECT, 2012.
