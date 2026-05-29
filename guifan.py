from rdkit import Chem

molecules = {
    '苯': 'c1ccccc1',
    '乙醇': 'CCO',
    '正丁醇（1-丁醇）': 'CCCCO',
    '异丁醇（2-甲基-1-丙醇）': 'CC(C)CO',
    '乙酸': 'CC(=O)O',
    '丙酮': 'CC(=O)C',
    '邻硝基甲苯': 'Cc1ccccc1[N+](=O)[O-]',
    '间硝基甲苯': 'Cc1cccc([N+](=O)[O-])c1',
    '对硝基甲苯': 'Cc1ccc([N+](=O)[O-])cc1',
    '吡啶': 'c1ccncc1',
    '呋喃': 'c1ccoc1'
}

print("=" * 60)
print(f"{'化合物名称':<20} {'输入SMILES':<25} {'规范SMILES':<25}")
print("=" * 60)

for name, smi in molecules.items():
    mol = Chem.MolFromSmiles(smi)
    if mol:
        canonical = Chem.MolToSmiles(mol, isomericSmiles=False)
        print(f"{name:<20} {smi:<25} {canonical:<25}")
    else:
        print(f"{name:<20} {smi:<25} {'解析失败':<25}")

print("=" * 60)
