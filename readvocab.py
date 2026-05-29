import pickle
import os

# -------------------------- 1. 配置文件路径 --------------------------
vocab_file_path = "data2/seqdata.vocab.pt"  # 替换为你的实际路径

# 检查文件是否存在
if not os.path.exists(vocab_file_path):
    raise FileNotFoundError(f"词汇表文件不存在：{vocab_file_path}")

# -------------------------- 2. 加载词汇表文件 --------------------------
print("正在加载词汇表文件...")
with open(vocab_file_path, 'rb') as f:
    vocab_list = pickle.load(f)  # 加载出列表格式的词汇表

# -------------------------- 3. 先查看列表的基础结构 --------------------------
print("\n===== 词汇表列表基础信息 =====")
print(f"词汇表列表长度：{len(vocab_list)}")
print(f"列表第一个元素的类型：{type(vocab_list[0])}")
print(f"列表第一个元素的内容：{vocab_list[0]}")  # 查看结构，方便解析

# -------------------------- 4. 解析列表格式的Vocab对象 --------------------------
# 先将列表转为字典（字段名→Vocab对象）
vocab_dict = {}
for item in vocab_list:
    # 适配OpenNMT-py的save_fields_to_vocab格式：(字段名, Vocab对象)
    if isinstance(item, (list, tuple)) and len(item) >= 2:
        field_name = item[0]  # 字段名（src/tgt/tgt_feat_0等）
        vocab_obj = item[1]  # 核心：torchtext.data.Vocab对象
        vocab_dict[field_name] = vocab_obj

print("\n===== 转换后的词汇表字典结构 =====")
print(f"词汇表包含的字段：{list(vocab_dict.keys())}")

# -------------------------- 5. 解析Vocab对象的核心属性 --------------------------
for field_name in ['src', 'tgt']:
    if field_name not in vocab_dict:
        print(f"\n⚠️  未找到{field_name}字段的词汇表")
        continue

    print(f"\n===== {field_name} 词汇表详情 =====")
    vocab_obj = vocab_dict[field_name]  # Vocab对象

    # 直接访问Vocab对象的核心属性（无需get方法）
    # stoi: token → ID 映射（字典）；itos: ID → token 映射（列表）
    stoi = vocab_obj.stoi if hasattr(vocab_obj, 'stoi') else {}
    itos = vocab_obj.itos if hasattr(vocab_obj, 'itos') else []

    # 1. 词汇表大小
    vocab_size = len(itos)
    print(f"词汇表总大小：{vocab_size}")

    # 2. 查看特殊token（逆合成场景常见）
    special_tokens = ['<pad>', '<unk>', '<sos>', '<eos>']
    for tok in special_tokens:
        if tok in stoi:
            print(f"特殊token {tok} → ID：{stoi[tok]}")

    # 3. 查看前20个普通token（分子字符）
    print(f"\n前20个普通token（ID→token）：")
    normal_tokens = [(idx, tok) for idx, tok in enumerate(itos)
                     if tok not in special_tokens]
    for idx, tok in normal_tokens:
        print(f"ID {idx:3d} → {tok}")

    # 4. 查看核心分子字符的ID
    target_tokens = ['C', 'N', 'O', '(', ')', '=', 'c', '1']
    print(f"\n指定分子字符的ID映射：")
    for tok in target_tokens:
        if tok in stoi:
            print(f"  {tok} → ID {stoi[tok]}")
        else:
            print(f"  {tok} → 未在词汇表中")