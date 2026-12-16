# Paper 8 v1.3 可复算材料包说明

## 环境与依赖版本
- 硬件：Apple M5 (16.0 GB)
- Python：`3.12.16`
- NumPy：`2.5.5`，SciPy：`1.18.1`，MLX：`0.32.5` (`MLX_ENABLE_TF32=0`)，Matplotlib：`3.11.2`

## 空目录快速复算验证
```bash
python3 replay_verify.py
```

## 完整端到端重跑命令（在项目根目录）
```bash
paper8_mve/.venv/bin/python paper8_mve/v1_3/step0_preregister_and_tests.py
paper8_mve/.venv/bin/python paper8_mve/v1_3/step1_dev_lock_stage2.py
paper8_mve/.venv/bin/python paper8_mve/v1_3/step2_run_stage1.py
paper8_mve/.venv/bin/python paper8_mve/v1_3/step3_run_stage2.py
paper8_mve/.venv/bin/python paper8_mve/v1_3/step4_replay_analyze_and_package.py
```

## 包内相对路径清单
全部文件及 SHA-256 校验值均列于同级 `manifest.sha256` 中（权重矩阵由 `SeedSequence([9132026, ...])` 确定性重建，哈希记录于 `results/observations.csv` 与 `dev_lock.json`）。
