# exps_lib

Библиотека для экспериментов по файн-тюнингу LLM с различными LoRA-оптимизаторами.

## Настройка окружения

### Требования
- [Conda](https://docs.conda.io/en/latest/miniconda.html) или Miniconda
- CUDA-совместимая GPU

### Установка

Создать и активировать окружение:

```bash
conda env create -f lora_llama_env.yaml
conda activate lora_llama_env
```

## Запуск экспериментов

Все скрипты находятся в директории `src/`. Запускать нужно из неё:

```bash
cd src/
```

### Доступные скрипты

| Скрипт | Оптимизатор |
|---|---|
| `lora_adam_sweep.sh` | LoRAAdam |
| `lora_muon_sweep.sh` | LoRAMuon |
| `lora_sgd_sweep.sh` | LoRASGD |
| `lora_pro_sweep.sh` | LoraPro |
| `lora_rite_sweep.sh` | LoRA-RITE |
| `spectral_gd_sweep.sh` | SpectralGD |
| `spectral_admm_rsvd.sh` | SpectralADMM (RSVD Y step) |
| `spectral_admm_pi.sh` | SpectralGD (Power Iteration Y step) |

Каждый скрипт проходит по всем датасетам: `boolq`, `piqa`, `siqa`, `obqa`, `qnli`, `multi_nli`.

### Запуск

```bash
bash lora_adam_sweep.sh
bash lora_muon_sweep.sh
bash lora_sgd_sweep.sh
bash lora_pro_sweep.sh
bash lora_rite_sweep.sh
bash spectral_gd_sweep.sh
```

### Логирование

Эксперименты логируются в [Weights & Biases](https://wandb.ai). Перед запуском убедитесь, что вы авторизованы:

```bash
wandb login
```

Чтобы отключить логгирование в wandb, нужно убрать флаг `--log-wandb`
