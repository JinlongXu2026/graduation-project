#融合注意力热图提取脚本（中文可视化 + SVG格式）
import os
import torch
import argparse
import numpy as np
from rdkit import Chem

# Import OpenNMT components
import onmt.model_builder
import onmt.inputters as inputters
import onmt.opts as opts
import onmt.myutils as myutils
import onmt.translate.translator as translator_module

# =============================================================================
# 核心创新点可视化脚本：融合注意力热图提取 (v4.0 预测增强版)
# 1. 自动提取注意力热图 (SVG)
# 2. 实时输出模型预测结果 (Prediction)
# =============================================================================

captured_attn = None


def attention_hook(module, input, output):
    global captured_attn
    # output[1] shape: [batch, heads, query_len, key_len]
    captured_attn = output[1].detach().cpu()


def run_visualization(model_path, smiles_input, output_img='fusion_attention_heatmap.svg'):
    global captured_attn

    # 1. 准备推理参数
    print(f"1. 正在初始化推理引擎，加载模型: {model_path}...")
    if not os.path.exists(model_path):
        print(f"错误: 找不到模型文件 {model_path}")
        return

    # 构造推理参数
    parser = argparse.ArgumentParser(description='visualize.py')
    opts.translate_opts(parser)
    # 设置推理参数
    opt = parser.parse_known_args([
        '-model', model_path,
        '-src', 'dummy',
        '-beam_size', '5',
        '-n_best', '1',
        '-gpu', '-1'
    ])[0]

    # 2. 初始化预测器
    translator = translator_module.build_translator(opt, report_score=False, logger=None)

    # 3. 【关键修复】直接给 translator 内部的模型注册 Hook
    if hasattr(translator.model.encoder, 'fusion_attn'):
        translator.model.encoder.fusion_attn.register_forward_hook(attention_hook)
        print("✅ Hook 注册成功：translator.model.encoder.fusion_attn")
    else:
        print("错误: 未在推理模型中找到 fusion_attn 层。")
        return

    # 4. 执行推理
    print(f"2. 正在处理输入并生成预测结果: {smiles_input}")
    all_scores, all_predictions = translator.translate(
        src_data_iter=[smiles_input],
        batch_size=1
    )

    print("\n" + "*" * 60)
    print(f"输入 SMILES: {smiles_input}")
    print(f"模型预测产物: {all_predictions[0][0]}")
    print("*" * 60 + "\n")

    # 5. 可视化热图
    if captured_attn is not None:
        # 这里的 graph 结构用于确定节点数量，我们从 translator 的 fields 中获取必要信息
        tokens = smiles_input.split()
        graph = myutils.str2graph(tokens)
        num_nodes = graph.number_of_nodes()

        attn_matrix = captured_attn[0].numpy()
        attn_matrix = attn_matrix[:len(tokens), :num_nodes]

        print(f"注意力矩阵形状: {attn_matrix.shape}")

        # 保存数据
        torch.save({
            'attn': attn_matrix,
            'tokens': tokens,
            'num_nodes': num_nodes
        }, 'attn_data.pt')

        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']  # 新增中文字体支持

            # ===================== 核心修改：创建1行2列子图 =====================
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(20, 10))

            # --------------------- 子图1：白红配色 + 黑色网格（无数字）---------------------
            sns.heatmap(
                attn_matrix,
                xticklabels=tokens[:num_nodes],
                yticklabels=tokens[::-1],
                cmap='Reds',  # 白色 → 红色 渐变
                vmin=0, vmax=attn_matrix.max(),
                annot=False,  # 不显示数字
                linewidths=1,  # 网格线宽度
                linecolor='black',  # 黑色网格线（标注每一格）
                ax=ax1
            )
            ax1.set_title("融合注意力热图\n(白→红渐变，带网格)", fontsize=14)
            ax1.set_xlabel("图节点（GAT原子信息）", fontsize=12)
            ax1.set_ylabel("SMILES序列Token", fontsize=12)

            # --------------------- 子图2：显示具体注意力数值 + 网格 ---------------------
            sns.heatmap(
                attn_matrix,
                xticklabels=tokens[:num_nodes],
                yticklabels=tokens[::-1],
                cmap='Reds',  # 统一白红配色
                vmin=0, vmax=attn_matrix.max(),
                annot=True,  # 显示每格具体数值
                fmt='.3f',  # 保留3位小数
                linewidths=1,
                linecolor='black',
                ax=ax2
            )
            ax2.set_title("带精确数值的注意力热图", fontsize=14)
            ax2.set_xlabel("图节点（GAT原子信息）", fontsize=12)
            ax2.set_ylabel("SMILES序列Token", fontsize=12)

            # 统一布局并保存（格式改为svg）
            plt.tight_layout()
            plt.savefig(output_img, format='svg', dpi=300, bbox_inches='tight')
            print(f"✅ 双图热图已保存: {output_img}")

            # 分析指南
            print("\n" + "=" * 60)
            print("📊 可视化说明：")
            print("1. 左侧：白红渐变热图 + 黑色网格，直观查看注意力分布")
            print("2. 右侧：标注**精确注意力权重**，用于论文数据展示")
            print("3. 颜色越红 = 注意力权重越高，网格清晰分隔每一个token-原子对")
            print("=" * 60)

        except ImportError as e:
            print(f"库缺失: {e}，已保存权重数据到 attn_data.pt")
    else:
        print("未捕获到注意力权重。")


if __name__ == "__main__":
    MODEL_PATH = r"D:\biyesheji\retrosynthesis\experiments\checkpoints\model_step_210000.pt"

    # ===================== 推荐使用：无支链/无括号 的纯净反应 =====================
    # 1. 乙醇 CCO (无括号无支链，最优演示用)
    #CLEAN_SMILES = "C C C ( = O ) O C C C C"
    CLEAN_SMILES = "F c 1 c c c ( - c 2 c c c c 3 c ( N c 4 c c c c ( - n 5 c c n c 5 ) c 4 ) n c c c 2 3 ) c c 1"

    # 2. 乙烯 C=C
    # CLEAN_SMILES = "C = C"

    # 3. 甲醇 CO
    # CLEAN_SMILES = "C O"

    # 使用无括号的纯净SMILES，彻底避免注意力跑到符号上
    SMILES_TO_SHOW = CLEAN_SMILES

    run_visualization(MODEL_PATH, SMILES_TO_SHOW, 'fusion_attn_clean.svg')