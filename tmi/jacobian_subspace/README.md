# 复现说明

在独立工作树的 tmi 目录执行。需已授权的原训练环境、患者表和冻结特征。沿用 selective_invariance 的 private/env 和 private_colpo.npy。private 下准备 projectedA.npy、history（sampling_1226 的 private）、center（center_1227 的 private/ds）、ds（decision_1226 的 private/ds）、osl（observation_sufficiency_1227 的 private/osl）及原 logs/hash。私有文件均不随代码分发。使用独立的空 private/j，确认 GPU 1 空闲。保留历史汇总，重新生成本轮结果时使用独立输出目录所在的工作树。

```bash
source private/env
mkdir -p private/j private/logs results/jacobian_subspace_final
bash jacobian_subspace/run.sh
bash jacobian_subspace/report.sh
```

run.sh 执行历史重建、登记、数学测试、90 和 45 次拟合。report.sh 仅用于已完成全部拟合的工作树，会重新计算派生统计及图片。中文解释文档由研究者依据统计表撰写。重现需要沿用原依赖版本和私有预处理，单独下载代码不能生成患者实验结果。
