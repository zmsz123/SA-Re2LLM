# SA-Re2LLM：基于顺序感知残差注意力的会话式推荐（Re2LLM 复现与改进）

本仓库基于 AAAI 2025 论文 [**Re2LLM: Reflective Reinforcement Large Language Model for Session-based Recommendation**](https://github.com/wang1351/Re2LLM) 的官方代码进行完整复现与算法创新（保留原作者全部 Git 提交记录），包含：

1. **环境适配与官方权重复现**：适配本机 CPU / CUDA 自动检测，将底座大模型统一替换为 DeepSeek（`deepseek-flash`），完成作者官方发布权重 `test_model.pth` 在 Movie 示例测试集上的端到端复现；
2. **反思探索模块复现**：严格限定在 400 条训练会话池内跑通多轮反思流程（320 次 DeepSeek API 调用），构建 20 条非空 Hint + 1 个空动作的知识库；
3. **核心创新（SA-Re2LLM）**：针对原方法将历史电影 BERT 向量直接均值池化、丢弃观看顺序与近期意图的局限，提出 **单向 GRU + 末次状态引导掩码注意力 + 768 维残差融合** 编码器，并实现顺序编码器与 PPO（Actor/Critic）的联合训练；
4. **严格对照实验与 5 轮重复评估**：在 400 训练 / 96 验证 / 98 有效测试划分下完成 20,000 步重训对比（Re2LLM vs SA-Re2LLM）及 5 组方法（Basic、Random Hint、All Hints、Re2LLM、SA-Re2LLM）的 5 轮独立测试评估。

---

## ⭐ 核心创新代码直达索引

| 功能模块 | 原版 Re2LLM 实现 | 本文新增创新文件 | 核心创新改动 |
| :--- | :--- | :--- | :--- |
| **会话序列构建** | 历史向量直接求平均，丢弃观看顺序 | [`sa_movie_data.py`](./sa_movie_data.py) | 复用冻结 BERT 编码缓存，按观看顺序构建补齐序列并记录真实有效长度 |
| **顺序感知编码器** | 无可训练编码器，状态为静态 768 维均值 | [`sa_session_encoder.py`](./sa_session_encoder.py) | 新增单向 GRU（`768 → 64`）、以末次有效隐状态为参考的掩码注意力层、线性投影（`64 → 768`）与残差相加 |
| **联合 PPO 更新** | 缓冲区存静态向量，仅更新 Actor 与 Critic | [`sa_ppo.py`](./sa_ppo.py) | 复用 `ReplayBuffer` 将状态栏改存会话索引，更新期重算序列编码，将 Actor 与 Critic 损失之和一次反传至共享编码器 |
| **训练与多轮评估** | 训练定期验证；`test.py` 逐会话推理 | [`train_sa_re2llm.py`](./train_sa_re2llm.py)<br>[`evaluate_sa_re2llm.py`](./evaluate_sa_re2llm.py) | 沿用断点续训与验证选优协议；检查点新增保存编码器及优化器状态，记录逐会话注意力权重与 5 轮测试均值 |

---

## 仓库目录结构

```text
.
├── movie/ & game/                         # 作者官方示例数据集与官方 21 维 Hint 知识库
├── test_model.pth                         # 作者官方发布的预训练 PPO Actor 权重
├── llm_client.py                          # DeepSeek API 统一客户端（新版 OpenAI SDK）
├── eval_metrics.py                        # Top-10 编号正则解析与 HR@K / NDCG@K 评估脚本
├── test.py                                # CPU/GPU 自动适配 + DeepSeek 官方权重测试入口
├── Reflective Exploration.ipynb           # 适配 DeepSeek 的反思探索模块复现 Notebook
├── PPO_discrete_main.py & ppo_discrete.py # 原版均值 PPO 重训入口与离散 PPO 实现
├── sa_movie_data.py                       # [创新] 有序会话序列数据构造
├── sa_session_encoder.py                  # [创新] GRU + 末次状态掩码注意力 + 768 维残差编码器
├── sa_ppo.py                              # [创新] 顺序编码器与 PPO 联合训练实现
├── train_sa_re2llm.py                     # [创新] SA-Re2LLM 训练与验证选优入口
├── evaluate_sa_re2llm.py                  # [创新] SA-Re2LLM 测试集 5 轮重复评估入口
├── evaluate_test_baselines.py             # Basic 与原版 PPO 测试集评估入口
├── course_impl/                           # 共享底层模块与数据准备脚本（已去除编号前缀）
│   ├── re2llm_data.py                     # 数据加载、Prompt 构造与推荐解析
│   ├── re2llm_agent.py                    # 冻结 BERT 文本特征编码
│   ├── fresh_recommendations.py           # DeepSeek 在线推荐请求封装与重试管理
│   ├── evaluate_hint_baselines.py         # Random Hint 与 All Hints 5 轮测试入口
│   ├── prepare_original_split.py          # 400 / 96 / 98 严格数据划分脚本
│   ├── generate_basic.py                  # 训练集 Basic 基准生成脚本
│   ├── finalize_training_basic.py         # 训练集 Basic 基准定稿脚本
│   ├── generate_validation_basic.py       # 验证集 Basic 基准生成脚本
│   └── prepare_original_states.py         # 原版均值池化状态预计算脚本
└── results/                               # 完整复现与对照实验产物（含最优权重 best.pt）
    ├── 1_official_ckpt_movie/             # 官方 test_model.pth 在 Movie 100 条上的复现输出
    ├── 2_reflective_exploration/          # 反思探索构建的 20 条 Hint 与构建统计
    ├── 3_data_splits/                     # 400 / 96 / 98 划分与 Basic 基准文件
    ├── 4_training_re2llm_20k/             # 原版均值 PPO 20,000 步训练日志、验证轨迹与 best.pt
    ├── 5_training_sa_re2llm_20k/          # SA-Re2LLM 20,000 步训练日志、验证轨迹与 best.pt
    └── 6_test_evaluation_5rounds/         # 5 组方法在 98 条固定测试集上的 5 轮评估结果
```

---

## 快速开始

### 1. 环境安装与配置
```bash
conda create -n re2llm-course python=3.10 -y
conda activate re2llm-course
pip install -r requirements.txt
```
复制 `.env.example` 为 `.env`，并填入你的 DeepSeek API Key（或直接在环境变量设置 `DEEPSEEK_API_KEY`）。

### 2. 官方发布权重（`test_model.pth`）复现
```bash
python test.py --dataset movie --testdir test_model --output output_movie
python eval_metrics.py --input output_movie.txt
```

### 3. SA-Re2LLM 训练与 5 轮测试（需将 `course_impl` 加入 `PYTHONPATH`）
```powershell
$env:PYTHONPATH = "course_impl"
# 离线检查数据、编码器与动作输出（不调用 API）
python train_sa_re2llm.py --check
# 20,000 步正式训练（默认每 1,000 步验证 3 轮选优）
python train_sa_re2llm.py --api-limit 30000
# 使用验证最优 best.pt 在 98 条测试集上重复评估 5 轮
python evaluate_sa_re2llm.py --repeats 5 --api-limit 600
```

---

## 核心实验结果汇总

### 1. 官方发布权重（`test_model.pth`）Movie 100 条示例测试集复现
| 实验来源 | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
| :--- | :---: | :---: | :---: | :---: |
| 论文原文 Re2LLM（GPT-4） | 0.4126 | 0.5735 | 0.2839 | 0.3358 |
| **本文复现（deepseek-flash）** | **0.3700** | **0.5800** | **0.2783** | **0.3458** |

### 2. 98 条固定 Movie 测试集 5 轮重复评估均值对比（统一 `deepseek-flash` 主干）
| 方法 | HR@5 | HR@10 | NDCG@5 | NDCG@10 |
| :--- | :---: | :---: | :---: | :---: |
| Basic | 0.3245 | 0.4429 | 0.1966 | 0.2339 |
| Random Hint | 0.2408 | 0.3408 | 0.1598 | 0.1921 |
| All Hints | 0.2918 | 0.3980 | 0.1906 | 0.2238 |
| Re2LLM（原版均值 PPO，20k `best.pt`） | 0.3306 | 0.4776 | 0.2200 | 0.2669 |
| **SA-Re2LLM（6k `best.pt`）** | **0.3469** | **0.4857** | **0.2288** | **0.2732** |

---

## 致谢与引用
本项目基于 AAAI 2025 论文 [Re2LLM](https://github.com/wang1351/Re2LLM) 官方开源代码进行复现与拓展，特此致谢原作者。
