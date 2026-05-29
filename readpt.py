import pickle
import os

# -------------------------- 1. 配置文件路径 --------------------------
# 替换为你实际的文件路径（比如 data2/seqdata.train.0.pt）
pt_file_path = "data2/seqdata.valid.0.pt"

# 检查文件是否存在
if not os.path.exists(pt_file_path):
    raise FileNotFoundError(f"文件不存在：{pt_file_path}")

# -------------------------- 2. 加载.pt文件 --------------------------
print("正在加载文件...")
with open(pt_file_path, 'rb') as f:
    dataset = pickle.load(f)  # 加载出Dataset对象

# -------------------------- 3. 查看Dataset基本信息 --------------------------
print("\n===== Dataset 基本信息 =====")
# 1. 样本总数
print(f"样本总数：{len(dataset)}")

# 2. 查看Dataset的字段（若有保留，之前代码中可能清空了fields，显示空列表）
print(f"绑定的Fields：{dataset.fields}")

# -------------------------- 4. 查看单个样本的详细内容 --------------------------
print("\n===== 第一个样本的详细内容 =====")
# 取第一个样本（Example对象）
first_example = dataset.examples[0]

# 查看样本的所有属性（src/tgt/graph等，取决于预处理时的定义）
example_attrs = [attr for attr in dir(first_example) if not attr.startswith('_')]
print(f"样本包含的属性：{example_attrs}")

# 逐个查看核心属性的值
# 1. 源文本（src）：可能是token列表或ID列表（取决于预处理阶段）
if hasattr(first_example, 'src'):
    print(f"src（源文本）：{type(first_example.src),first_example.src[:20]}")  # 只显示前20个token，避免过长

# 2. 目标文本（tgt）
if hasattr(first_example, 'tgt'):
    print(f"tgt（目标文本）：{type(first_example.tgt),first_example.tgt[:20]}")

# 3. 图特征（graph）：之前代码中添加的属性
if hasattr(first_example, 'graph'):
    print(f"graph（图结构）：{type(first_example.graph),first_example.graph}")

# 4. 其他属性（如长度、特征等）
if hasattr(first_example, 'indices'):
    print(f"索引：{type(first_example.indices),first_example.indices}")

# -------------------------- 5. 查看多个样本（可选） --------------------------
print("\n===== 前3个样本的src长度 =====")
for i in range(3):
    src_len = len(dataset.examples[i].src) if hasattr(dataset.examples[i], 'src') else 0
    print(f"样本{i}的src长度：{src_len}")