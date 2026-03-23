# 🧠 ML Forge — 机器学习锻造工坊

端到端机器学习应用框架，覆盖特征工程、模型训练、评估推理全流程。

**说明**: 机器学习 Pipeline、模型训练与推理  
**核心特征**: 特征工程 → 模型训练 → 评估指标

## 项目结构

```
seed2.0/
├── config/             # 配置文件 (YAML)
│   └── default.yaml    # 默认参数
├── src/
│   ├── data/           # 数据加载与预处理
│   │   ├── loader.py       # 数据加载器
│   │   └── preprocessor.py # 数据清洗/编码
│   ├── features/       # 特征工程
│   │   └── engineering.py  # 特征构建/选择/变换
│   ├── models/         # 模型定义与训练
│   │   ├── trainer.py      # 训练器 (sklearn/pytorch)
│   │   └── predictor.py    # 推理预测
│   ├── evaluation/     # 评估指标
│   │   └── metrics.py      # 分类/回归/Ranking 指标
│   ├── utils/          # 工具函数
│   │   └── io_utils.py     # 序列化/日志
│   └── pipeline.py     # 主 Pipeline 编排
├── notebooks/          # Jupyter 探索
│   ├── 01_eda.ipynb
│   └── 02_experiment.ipynb
├── tests/              # 单元测试
│   └── test_pipeline.py
├── models/             # 模型产物 (gitignore)
├── reports/            # 评估报告
├── pyproject.toml
├── requirements.txt
├── Makefile
└── README.md
```

## 快速开始

```bash
# 1. 创建虚拟环境
python -m venv .venv && source .venv/bin/activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 运行 Pipeline
make run

# 4. 运行测试
make test
```

## Pipeline 流程

```
原始数据 → 数据加载 → 预处理 → 特征工程 → 模型训练 → 评估 → 推理服务
                        ↓           ↓           ↓
                   缺失值处理    特征选择     超参搜索
                   编码/标准化   特征变换     交叉验证
```

## 参考项目

- [MLOps-Basics](https://github.com/graviraja/MLOps-Basics) — MLOps 全流程入门
- [hands-on-ml3](https://github.com/ageron/handson-ml3) — Scikit-Learn/Keras 实战
- [ML-From-Scratch](https://github.com/eriklindernoren/ML-From-Scratch) — 算法原理实现
- [evidently](https://github.com/evidentlyai/evidently) — 模型监控与评估
- [feature-engine](https://github.com/feature-engine/feature_engine) — 特征工程库

## License

MIT
