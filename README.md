## 项目名称

**基于 LLaMA-Factory + Qwen2.5-VL 的多模态医疗图像诊断模型微调实践**

---

## 一、项目简介

本项目基于 **LLaMA-Factory** 框架，对 **Qwen2.5-VL-7B-Instruct** 多模态大模型进行 **LoRA 微调**，构建一个面向医疗场景的 **多模态医学图像诊断模型**。

模型通过联合理解 **医学影像（CT / MRI 等）+ 自然语言描述**，实现对医学影像的分析与辅助诊断，旨在提升医生处理医学影像的效率，为临床诊断提供智能参考。

项目以真实医疗场景为背景，使用公开医学多模态数据集进行训练，完整覆盖了从 **环境搭建、数据准备、模型训练、参数配置、模型导出** 的完整流程。

---

## 二、项目目标

* 掌握 **多模态大模型（Vision-Language Model）** 的微调流程
* 基于 **Qwen2.5-VL-7B** 构建医疗图像理解能力
* 使用 **LoRA** 方式降低显存消耗，实现高效微调
* 训练一个能够对医学影像给出诊断建议的多模态模型

---

## 三、技术栈与工具

* **多模态模型**：Qwen2.5-VL-7B-Instruct
* **训练框架**：LLaMA-Factory
* **微调方式**：LoRA（Low-Rank Adaptation）
* **训练阶段**：Supervised Fine-Tuning（SFT）
* **数据集**：mllm_data_tiny（医学多模态数据集）
* **硬件环境**：NVIDIA V100 24GB
* **训练时长**：约 50+ 小时

---

## 四、数据集说明

* **数据集名称**：`mllm_data_tiny`
* **数据规模**：约 2 万张医学影像
* **数据类型**：

  * CT
  * MRI
  * 超声
* **任务形式**：

  * 图像 + 文本描述
  * 图像理解与医学问答

该数据集适用于多模态医学图像分析与计算机视觉研究。

---

## 五、环境搭建

### 1. 拉取代码

```bash
git clone --depth 1 https://github.com/hiyouga/LLaMA-Factory.git
cd LLaMA-Factory
```

### 2. 安装依赖

```bash
pip install -e ".[torch,metrics]"
```

### 3. 端口映射（用于 WebUI）

```bash
export GRADIO_SERVER_PORT=7860
export GRADIO_ROOT_PATH=/${JUPYTER_NAME}/proxy/7860/
```

### 4. 启动 WebUI

```bash
llamafactory-cli webui
```

---

## 六、模型微调配置

### 1. 基本配置（WebUI 中）

* **Model name**：Qwen2.5-VL-7B-Instruct
* **Model path**：`models/Qwen2.5-VL-7B-Instruct`
* **Finetuning method**：LoRA
* **Stage**：Supervised Fine-Tuning
* **Dataset**：mllm_data_tiny
* **Output dir**：

  ```
  saves/Qwen2.5-VL/lora/Qwen2.5-VL-sft-demo1
  ```

---

### 2. 完整训练命令

```bash
llamafactory-cli train \
  --do_train True \
  --model_name_or_path models/Qwen2.5-VL-7B-Instruct \
  --preprocessing_num_workers 16 \
  --finetuning_type lora \
  --template qwen2_vl \
  --flash_attn auto \
  --dataset_dir data \
  --dataset mllm_med \
  --cutoff_len 1024 \
  --learning_rate 5e-05 \
  --num_train_epochs 3.0 \
  --max_samples 100000 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --lr_scheduler_type cosine \
  --max_grad_norm 1.0 \
  --logging_steps 5 \
  --save_steps 3000 \
  --warmup_steps 0 \
  --optim adamw_torch \
  --packing False \
  --report_to none \
  --output_dir saves/Qwen2.5-VL/lora/Qwen2.5-VL-sft-demo1 \
  --bf16 True \
  --plot_loss True \
  --ddp_timeout 180000000 \
  --include_num_input_tokens_seen True \
  --lora_rank 8 \
  --lora_alpha 16 \
  --lora_dropout 0 \
  --lora_target all
```

---

## 七、模型导出

训练完成后，需要将 **LoRA 权重与基座模型合并**，导出最终模型。

### 操作步骤（WebUI）：

1. 切换到 **Expert** 标签
2. 配置参数：

   * **Model path**：

     ```
     models/Qwen2.5-VL-7B-Instruct
     ```
   * **Checkpoint path**：

     ```
     saves/Qwen2.5-VL/lora/Qwen2.5-VL-sft-demo1
     ```
   * **Export path**：

     ```
     Qwen2.5-VL-sft-final
     ```
3. 点击 **开始导出**

导出完成后，会在 LLaMA-Factory 根目录下生成：

```
Qwen2.5-VL-sft-final/
```

该目录即为 **可直接部署和推理的完整模型**。

---

## 八、项目总结

本项目完整实践了 **多模态医疗大模型微调流程**，验证了 Qwen2.5-VL 在医学图像理解场景下的可行性。通过 LoRA 微调方式，在有限显存条件下实现了高效训练，为多模态模型在医疗辅助诊断领域的应用提供了实践参考。

---

