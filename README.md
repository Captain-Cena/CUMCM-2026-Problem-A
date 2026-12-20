这是2026数模国赛省一团队资料开源

## 1. 项目简介

2026年全国大学生数学建模竞赛 A 题——药材的烘干问题。

本仓库包含团队的竞赛论文、正式提交的计算结果与完整 Python 求解代码，供数学建模学习与数值方法交流参考。求解代码采用正式提交版本，另补充数据预处理与纯 Python Excel 导出程序。

## 2. 工程目录

请下载整个仓库（GitHub 页面 Code → Download ZIP），解压到同一个项目目录。不要单独复制某个 Python 文件运行。

```text
项目根目录/
├── code/                  # 全部Python源码
├── 附件/
│   ├── 附件1.xlsx         # 烘房温度及水分浓度数据
│   └── 附件2.xlsx         # 药材半径变化数据
├── 2026国赛A.pdf          # 竞赛论文
├── result1.xlsx           # 问题一提交结果
├── result2.xlsx           # 问题二提交结果
├── result3.xlsx           # 问题三提交结果
├── result4.xlsx           # 问题四提交结果
└── README.md
```

运行后创建以下目录，无需另外下载：

```text
results/                   # 数值解、JSON及核验记录
├── problem2_current/
├── problem3/
├── problem4/
└── ...
figures/                   # 部分统计图
reports/                   # 部分验证报告
tmp/                       # 临时文件
recomputed/                # 重新导出的Excel（不覆盖原始提交结果）
```

## 3. 环境配置

原计算环境为 Python 3.14.7，NumPy 2.5.2、SciPy 1.18.0、Matplotlib 3.11.1、OpenPyXL 3.1.5。安装可用版本：

```bash
python -m pip install numpy scipy matplotlib openpyxl
```

如果系统中有多个 Python 解释器，请确保安装依赖及运行代码使用同一解释器。在终端切换至项目根目录（即包含 code 和 附件 文件夹的目录），创建必要的输出目录：

```bash
python -c "from pathlib import Path; [Path(p).mkdir(exist_ok=True) for p in ('results','figures','reports','tmp')]"
```

以下命令均在项目根目录执行。默认运行采用原论文的高精度配置，部分求解需要较长时间，不建议同时启动多组重计算。

## 4. 数据预处理

必需文件：`code/extract_inputs.py`、`附件/附件1.xlsx`、`附件/附件2.xlsx`。

```bash
python code/extract_inputs.py
```

生成 `results/environment.json`（烘房环境数据）、`results/radius_input.json`（半径数据）、`results/data_audit.json`（数据读取记录）。

## 5. 各问题运行方法

### 5.1 问题一

采用 Bessel 级数解析解、有限体积法和 BDF 方法。

所需文件：
- `code/problem1.py`、`code/analytical.py`
- `results/environment.json`（第4节生成）

```bash
python code/problem1.py
```

结果位于 `results/`，包括温度、水分浓度、解析对照、数值验证及 `excel_data.json`。

附加敏感性分析需 `code/sensitivity_q1.py`，以及上述主程序和输入：

```bash
python code/sensitivity_q1.py --project-root . --output results/q1_hm_D0_sensitivity.json
```

### 5.2 问题二

采用表层加密网格、有限体积法及 BDF 方法求解耦合非线性偏微分方程。

所需文件：
- `code/problem2.py`、`code/materials.py`
- `results/environment.json`（第4节生成）

```bash
python code/problem2.py
```

主结果为 `results/problem2_current/solution.npz`、`solver.json`、`tables.json`、`excel_data.json`。主求解不依赖问题一结果。

收敛性验证和敏感性分析另需 `code/verify_problem2.py`、`code/sensitivity_problem2.py`：

```bash
python code/verify_problem2.py
python code/sensitivity_problem2.py
```

### 5.3 问题三

计算药材各处水分浓度满足烘干要求时所需的时间。

所需文件：
- `code/problem3.py`、`code/run_problem3.py`、`code/materials.py`
- `results/environment.json`（第4节生成）

```bash
python code/run_problem3.py
```

生成 `results/problem3/solution.npz` 和 `solver.json`。主求解不依赖问题二结果。

环境外推、收敛性验证、蒙特卡洛及汇总另需以下命令中的 Python 文件：

```bash
python code/analyze_environment3.py
python code/refine_problem3.py
python code/verify_problem3_uniform.py
python code/verify_problem3_center.py
python code/monte_carlo_problem3.py
python code/summarize_problem3.py
```

- `analyze_environment3.py` 生成环境分析及 `bootstrap_plateaus.npz`。
- `monte_carlo_problem3.py` 依赖上一步的随机样本，进行512次完整非线性PDE求解，生成 `monte_carlo_raw.json`。
- `summarize_problem3.py` 还需要问题二的 `results/problem2_current/solution.npz` 进行前3小时衔接对照。
- 上述附加实验可能耗时较长；仅重算主结果时不必运行它们。

### 5.4 问题四

考虑药材径向收缩及相变潜热影响。

所需文件：
- `code/problem4.py`、`code/run_problem4.py`
- `附件/附件1.xlsx`、`附件/附件2.xlsx`

```bash
python code/run_problem4.py
```

分别重算不含潜热和考虑潜热的两套模型，生成 `results/problem4/solution.npz`、`latent_solution.npz` 及对应JSON文件。问题四主求解不需要前三问结果。

收敛性实验及验证另需 `code/summarize_problem4.py`、`code/verify_problem4.py`，执行：

```bash
python code/run_problem4.py --suite convergence
python code/run_problem4.py --suite scenarios
python code/summarize_problem4.py
python code/verify_problem4.py --limits
python code/verify_problem4.py
```

其中汇总程序依赖前面的正式求解、收敛性实验及情景计算结果。

问题四蒙特卡洛分析另需 `code/monte_carlo_problem4.py`、`code/summarize_monte_carlo_problem4.py`，以及问题三生成的 `results/problem3/bootstrap_plateaus.npz`、`results/problem3/monte_carlo_raw.json`。先完成问题三相应的统计实验再运行：

```bash
python code/monte_carlo_problem4.py
python code/monte_carlo_problem4.py --stage checks
python code/summarize_monte_carlo_problem4.py
```

结果位于 `results/problem4_monte_carlo/`，统计图位于 `figures/problem4_monte_carlo/`。

### 5.5 端面效应验证

所需文件：`code/verify_end_face.py`（内置环境观测数据）。

```bash
python code/verify_end_face.py
```

可独立运行，无需其他问题结果。输出保存在 `code/endface_results/`。

## 6. Excel 结果导出

完成数据预处理和四问主求解后，直接运行：

```bash
python code/export_results.py
```

导出程序读取：

| 问题 | 需要的已生成文件 |
| ---- | ---- |
| 1 | results/excel_data.json |
| 2 | results/problem2_current/excel_data.json |
| 3 | results/problem3/solution.npz |
| 4 | results/problem4/solution.npz |

也可以只导出一问，例如：

```bash
python code/export_results.py --question 2
```

导出的文件位于 `recomputed/result1.xlsx` 至 `recomputed/result4.xlsx`，使用四位小数格式（终止时间保留精度）。问题四导出不含潜热的主模型，超出药材当前半径的位置为空白。无需 Node.js 或空白模板；不会覆盖根目录中的原始正式提交结果。

## 7. 论文及正式提交结果

- [竞赛论文](./2026国赛A.pdf)
- [问题一结果](./result1.xlsx)
- [问题二结果](./result2.xlsx)
- [问题三结果](./result3.xlsx)
- [问题四结果](./result4.xlsx)

四张原始提交表格与论文对应。不同计算机、库版本的复算结果可能存在微小数值差异。
