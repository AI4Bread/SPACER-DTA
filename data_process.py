"""
SPEACER Model - Data Processing Module
Data preprocessing for SPEACER model with S3-compatible atom features 
"""
import os
import json
import pickle
import pandas as pd
import numpy as np
from collections import OrderedDict
from rdkit import Chem
import torch
from torch.utils.data import Dataset
from config import config
from torch_geometric.data import Data
from torch_geometric.utils import add_self_loops, degree
from tqdm import tqdm
from sklearn.model_selection import train_test_split

def dic_normalize(dic):
    max_value = dic[max(dic, key=dic.get)]
    min_value = dic[min(dic, key=dic.get)]
    interval = float(max_value) - float(min_value)
    for key in dic.keys():
        dic[key] = (dic[key] - min_value) / interval
    dic['X'] = (max_value + min_value) / 2.0
    return dic

def generate_cold_start_csvs(dataset_name=None, seed=42):
    if dataset_name is None:
        dataset_name = config.data.DATASET
    print(f'Generating splits for {dataset_name}.')
    fpath = f'data/{dataset_name}/'
    ligands = json.load(open(fpath + 'ligands_can.txt'), object_pairs_hook=OrderedDict)
    proteins = json.load(open(fpath + 'proteins.txt'), object_pairs_hook=OrderedDict)
    affinity = pickle.load(open(fpath + 'Y', 'rb'), encoding='latin1')
    if dataset_name == 'davis':
        affinity = [-np.log10(y / 1000000000.0) for y in affinity]
    affinity = np.asarray(affinity)
    rows, cols = np.where(np.isnan(affinity) == False)
    all_data = []
    prot_keys = list(proteins.keys())
    for pair_ind in range(len(rows)):
        tkey = prot_keys[cols[pair_ind]]
        if not valid_target(tkey, dataset_name):
            continue
        drug_smiles = Chem.MolToSmiles(Chem.MolFromSmiles(ligands[list(ligands.keys())[rows[pair_ind]]]), isomericSmiles=True)
        all_data.append({'compound_iso_smiles': drug_smiles, 'target_sequence': proteins[tkey], 'target_key': tkey, 'affinity': affinity[rows[pair_ind], cols[pair_ind]]})
    df_all = pd.DataFrame(all_data)
    unique_drugs = df_all['compound_iso_smiles'].unique()
    unique_targets = df_all['target_key'].unique()
    modes = {'standard': None, 'new_drug': ['compound_iso_smiles'], 'new_target': ['target_key'], 'all_new': ['compound_iso_smiles', 'target_key']}
    out_dir = 'data/rigorous_split'
    os.makedirs(out_dir, exist_ok=True)
    for mode_name, entities in modes.items():
        if mode_name == 'standard':
            from sklearn.model_selection import train_test_split
            train_val, test = train_test_split(df_all, test_size=0.1, random_state=seed)
            train, val = train_test_split(train_val, test_size=0.1111, random_state=seed)
            folds = {'train': train, 'valid': val, 'test': test}
        else:
            folds = create_fold_setting_cold(df_all, seed, [0.8, 0.1, 0.1], entities)
        for split in ['train', 'valid', 'test']:
            fname = f'{out_dir}/{dataset_name}_{mode_name}_{split}_seed{seed}.csv'
            folds[split].to_csv(fname, index=False)
            print(f'Saved {mode_name} {split}: {fname}')

def generate_cold_start_folds(dataset_name, split_mode, seed=42, n_folds=5):
    if split_mode == 'standard':
        raise ValueError('Cold-start cross-validation requires new_drug, new_target, or all_new.')
    print(f'\n {dataset_name}: Generating {n_folds}-fold {split_mode} splits.')
    fpath = f'data/{dataset_name}/'
    ligands = json.load(open(fpath + 'ligands_can.txt'), object_pairs_hook=OrderedDict)
    proteins = json.load(open(fpath + 'proteins.txt'), object_pairs_hook=OrderedDict)
    affinity = pickle.load(open(fpath + 'Y', 'rb'), encoding='latin1')
    if dataset_name == 'davis':
        affinity = [-np.log10(y / 1000000000.0) for y in affinity]
    affinity = np.asarray(affinity)
    rows, cols = np.where(np.isnan(affinity) == False)
    all_data = []
    prot_keys = list(proteins.keys())
    lig_keys = list(ligands.keys())
    for pair_ind in range(len(rows)):
        tkey = prot_keys[cols[pair_ind]]
        if not valid_target(tkey, dataset_name):
            continue
        drug_smiles = Chem.MolToSmiles(Chem.MolFromSmiles(ligands[lig_keys[rows[pair_ind]]]), isomericSmiles=True)
        all_data.append({'compound_iso_smiles': drug_smiles, 'target_sequence': proteins[tkey], 'target_key': tkey, 'affinity': affinity[rows[pair_ind], cols[pair_ind]]})
    df_all = pd.DataFrame(all_data)
    entity_cols = {'new_drug': ['compound_iso_smiles'], 'new_target': ['target_key'], 'all_new': ['compound_iso_smiles', 'target_key']}[split_mode]
    rng = np.random.RandomState(seed)
    entity_groups = {}
    for col in entity_cols:
        unique_vals = df_all[col].drop_duplicates().values
        rng.shuffle(unique_vals)
        entity_groups[col] = np.array_split(unique_vals, n_folds)
        print(f'   {col}: {len(unique_vals)} entities; approximately {len(unique_vals) // n_folds} per fold')
    out_dir = 'data/rigorous_split'
    os.makedirs(out_dir, exist_ok=True)
    val_frac = 0.1 / (1.0 - 1.0 / n_folds)
    fold_info = []
    for fold in range(n_folds):
        test_mask = pd.Series(True, index=df_all.index)
        for col in entity_cols:
            test_entities = set(entity_groups[col][fold])
            test_mask = test_mask & df_all[col].isin(test_entities)
        test = df_all[test_mask].copy()
        train_val = df_all.copy()
        for col in entity_cols:
            train_val = train_val[~train_val[col].isin(entity_groups[col][fold])]
        val_mask = pd.Series(True, index=train_val.index)
        validation_entities = {}
        for col in entity_cols:
            available = np.concatenate([entity_groups[col][j] for j in range(n_folds) if j != fold])
            n_val = max(1, int(len(available) * val_frac))
            val_entities = set(rng.choice(available, size=n_val, replace=False))
            validation_entities[col] = val_entities
            val_mask = val_mask & train_val[col].isin(val_entities)
        val = train_val[val_mask].copy()
        train = train_val.copy()
        for col in entity_cols:
            train = train[~train[col].isin(validation_entities[col])]
        for split_name, split_df in [('train', train), ('valid', val), ('test', test)]:
            fname = f'{out_dir}/{dataset_name}_{split_mode}_fold{fold}_{split_name}_seed{seed}.csv'
            split_df.to_csv(fname, index=False)
        fold_info.append({'fold': fold, 'train': len(train), 'valid': len(val), 'test': len(test), 'test_drugs': test['compound_iso_smiles'].nunique() if 'compound_iso_smiles' in test.columns else None, 'test_targets': test['target_key'].nunique() if 'target_key' in test.columns else None})
        print(f'Fold {fold}: train={len(train)}, valid={len(val)}, test={len(test)}')
    print(f' Saved {n_folds}-fold splits to {out_dir}/')
    return fold_info

def create_fold_setting_cold(df, fold_seed, frac, entities):
    """create cold-split where given one or multiple columns, it first splits based on
    entities in the columns and then maps all associated data points to the partition

    Args:
            df (pd.DataFrame): dataset dataframe
            fold_seed (int): the random seed
            frac (list): a list of train/valid/test fractions
            entities (Union[str, List[str]]): either a single "cold" entity or a list of
                    "cold" entities on which the split is done

    Returns:
            dict: a dictionary of splitted dataframes, where keys are train/valid/test and values correspond to each dataframe
    """
    if isinstance(entities, str):
        entities = [entities]
    train_frac, val_frac, test_frac = frac
    test_entity_instances = [df[e].drop_duplicates().sample(frac=test_frac, replace=False, random_state=fold_seed).values for e in entities]
    test = df.copy()
    for entity, instances in zip(entities, test_entity_instances):
        test = test[test[entity].isin(instances)]
    if len(test) == 0:
        raise ValueError('No test samples found. Try another seed, increasing the test frac or a less stringent splitting strategy.')
    train_val = df.copy()
    for i, e in enumerate(entities):
        train_val = train_val[~train_val[e].isin(test_entity_instances[i])]
    val_entity_instances = [train_val[e].drop_duplicates().sample(frac=val_frac / (1 - test_frac), replace=False, random_state=fold_seed).values for e in entities]
    val = train_val.copy()
    for entity, instances in zip(entities, val_entity_instances):
        val = val[val[entity].isin(instances)]
    if len(val) == 0:
        raise ValueError('No validation samples found. Try another seed, increasing the test frac or a less stringent splitting strategy.')
    train = train_val.copy()
    for i, e in enumerate(entities):
        train = train[~train[e].isin(val_entity_instances[i])]
    return {'train': train.reset_index(drop=True), 'valid': val.reset_index(drop=True), 'test': test.reset_index(drop=True)}

class PairData(Data):

    def __inc__(self, key, value, *args, **kwargs):
        if key == 'edge_index':
            return self.x.size(0)
        if key == 'protein_edge_index':
            return self.protein_x.size(0)
        if key == 'orig_protein_edge_index':
            return self.protein_x.size(0)
        return super().__inc__(key, value, *args, **kwargs)

def one_of_k_encoding(x, allowable_set):
    if x not in allowable_set:
        raise Exception(f'input {x}not in allowable set {allowable_set}')
    return list(map(lambda s: x == s, allowable_set))

def one_of_k_encoding_unk(x, allowable_set):
    """One-hot encoding with unknown handling"""
    if x not in allowable_set:
        x = allowable_set[-1]
    return list(map(lambda s: x == s, allowable_set))

def atom_features(atom):
    symbol_encoding = one_of_k_encoding_unk(atom.GetSymbol(), config.data.ATOM_SYMBOLS)
    degree_encoding = one_of_k_encoding(atom.GetDegree(), config.data.ATOM_DEGREES)
    totalHs_encoding = one_of_k_encoding_unk(atom.GetTotalNumHs(), config.data.ATOM_TOTAL_HS)
    try:
        valence = atom.GetImplicitValence() if hasattr(atom, 'GetImplicitValence') else atom.GetValence(False)
    except:
        valence = 0
    implicit_valence_encoding = one_of_k_encoding_unk(valence, config.data.ATOM_IMPLICIT_VALENCES)
    is_aromatic = [int(atom.GetIsAromatic())]
    features = np.array(symbol_encoding + degree_encoding + totalHs_encoding + implicit_valence_encoding + is_aromatic, dtype=np.float32)
    return features

def find_densest_window(all_pos, L_full: int, max_len: int):
    if L_full <= max_len:
        return (0, L_full)
    if not all_pos:
        return (0, max_len)
    pos = sorted(all_pos)
    best_i, best_j = (0, 0)
    i = 0
    for j in range(len(pos)):
        while pos[j] - pos[i] >= max_len:
            i += 1
        if j - i > best_j - best_i:
            best_i, best_j = (i, j)
    start = pos[best_i]
    start = max(0, min(start, L_full - max_len))
    return (start, start + max_len)

def smile_to_graph_pyg(smile):
    mol = Chem.MolFromSmiles(smile)
    if mol is None:
        return None
    features = []
    valid_atoms = []
    for i, atom in enumerate(mol.GetAtoms()):
        feat = atom_features(atom)
        features.append(feat)
        valid_atoms.append(i)
    if len(features) == 0:
        return None
    x = torch.tensor(np.array(features), dtype=torch.float)
    num_nodes = x.size(0)
    src, dst = ([], [])
    for bond in mol.GetBonds():
        start, end = (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        if start in valid_atoms and end in valid_atoms:
            s = valid_atoms.index(start)
            e = valid_atoms.index(end)
            src += [s, e]
            dst += [e, s]
    edge_index = torch.tensor([src, dst], dtype=torch.long)
    if edge_index.numel() == 0:
        edge_index = torch.arange(num_nodes, dtype=torch.long).unsqueeze(0).repeat(2, 1)
        edge_weight = torch.ones(num_nodes, dtype=torch.float)
    else:
        edge_index, _ = add_self_loops(edge_index, num_nodes=num_nodes)
        row, col = edge_index
        deg = degree(row, num_nodes, dtype=x.dtype)
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt[deg_inv_sqrt == float('inf')] = 0
        edge_weight = deg_inv_sqrt[row] * deg_inv_sqrt[col]
    return (x, edge_index, edge_weight)
pro_res_table = ['A', 'C', 'D', 'E', 'F', 'G', 'H', 'I', 'K', 'L', 'M', 'N', 'P', 'Q', 'R', 'S', 'T', 'V', 'W', 'Y', 'X']
pro_res_aliphatic_table = ['A', 'I', 'L', 'M', 'V']
pro_res_aromatic_table = ['F', 'W', 'Y']
pro_res_polar_neutral_table = ['C', 'N', 'Q', 'S', 'T']
pro_res_acidic_charged_table = ['D', 'E']
pro_res_basic_charged_table = ['H', 'K', 'R']
res_weight_table = {'A': 71.08, 'C': 103.15, 'D': 115.09, 'E': 129.12, 'F': 147.18, 'G': 57.05, 'H': 137.14, 'I': 113.16, 'K': 128.18, 'L': 113.16, 'M': 131.2, 'N': 114.11, 'P': 97.12, 'Q': 128.13, 'R': 156.19, 'S': 87.08, 'T': 101.11, 'V': 99.13, 'W': 186.22, 'Y': 163.18}
res_pka_table = {'A': 2.34, 'C': 1.96, 'D': 1.88, 'E': 2.19, 'F': 1.83, 'G': 2.34, 'H': 1.82, 'I': 2.36, 'K': 2.18, 'L': 2.36, 'M': 2.28, 'N': 2.02, 'P': 1.99, 'Q': 2.17, 'R': 2.17, 'S': 2.21, 'T': 2.09, 'V': 2.32, 'W': 2.83, 'Y': 2.32}
res_pkb_table = {'A': 9.69, 'C': 10.28, 'D': 9.6, 'E': 9.67, 'F': 9.13, 'G': 9.6, 'H': 9.17, 'I': 9.6, 'K': 8.95, 'L': 9.6, 'M': 9.21, 'N': 8.8, 'P': 10.6, 'Q': 9.13, 'R': 9.04, 'S': 9.15, 'T': 9.1, 'V': 9.62, 'W': 9.39, 'Y': 9.62}
res_pkx_table = {'A': 0.0, 'C': 8.18, 'D': 3.65, 'E': 4.25, 'F': 0.0, 'G': 0, 'H': 6.0, 'I': 0.0, 'K': 10.53, 'L': 0.0, 'M': 0.0, 'N': 0.0, 'P': 0.0, 'Q': 0.0, 'R': 12.48, 'S': 0.0, 'T': 0.0, 'V': 0.0, 'W': 0.0, 'Y': 0.0}
res_pl_table = {'A': 6.0, 'C': 5.07, 'D': 2.77, 'E': 3.22, 'F': 5.48, 'G': 5.97, 'H': 7.59, 'I': 6.02, 'K': 9.74, 'L': 5.98, 'M': 5.74, 'N': 5.41, 'P': 6.3, 'Q': 5.65, 'R': 10.76, 'S': 5.68, 'T': 5.6, 'V': 5.96, 'W': 5.89, 'Y': 5.96}
res_hydrophobic_ph2_table = {'A': 47, 'C': 52, 'D': -18, 'E': 8, 'F': 92, 'G': 0, 'H': -42, 'I': 100, 'K': -37, 'L': 100, 'M': 74, 'N': -41, 'P': -46, 'Q': -18, 'R': -26, 'S': -7, 'T': 13, 'V': 79, 'W': 84, 'Y': 49}
res_hydrophobic_ph7_table = {'A': 41, 'C': 49, 'D': -55, 'E': -31, 'F': 100, 'G': 0, 'H': 8, 'I': 99, 'K': -23, 'L': 97, 'M': 74, 'N': -28, 'P': -46, 'Q': -10, 'R': -14, 'S': -5, 'T': 13, 'V': 76, 'W': 97, 'Y': 63}
res_weight_table = dic_normalize(res_weight_table)
res_pka_table = dic_normalize(res_pka_table)
res_pkb_table = dic_normalize(res_pkb_table)
res_pkx_table = dic_normalize(res_pkx_table)
res_pl_table = dic_normalize(res_pl_table)
res_hydrophobic_ph2_table = dic_normalize(res_hydrophobic_ph2_table)
res_hydrophobic_ph7_table = dic_normalize(res_hydrophobic_ph7_table)

def residue_features(residue):
    """Residue features for protein graph (from DTA)"""
    res_property1 = [1 if residue in pro_res_aliphatic_table else 0, 1 if residue in pro_res_aromatic_table else 0, 1 if residue in pro_res_polar_neutral_table else 0, 1 if residue in pro_res_acidic_charged_table else 0, 1 if residue in pro_res_basic_charged_table else 0]
    res_property2 = [res_weight_table[residue], res_pka_table[residue], res_pkb_table[residue], res_pkx_table[residue], res_pl_table[residue], res_hydrophobic_ph2_table[residue], res_hydrophobic_ph7_table[residue]]
    return np.array(res_property1 + res_property2)

def PSSM_calculation(aln_file, pro_seq):
    """Calculate PSSM matrix from alignment file"""
    pfm_mat = np.zeros((len(pro_res_table), len(pro_seq)))
    if not os.path.exists(aln_file):
        return pfm_mat
    valid = 0
    with open(aln_file, 'r') as f:
        for raw in f:
            line = raw.strip()
            if len(line) != len(pro_seq):
                continue
            valid += 1
            for pos, res in enumerate(line):
                if res in pro_res_table:
                    pfm_mat[pro_res_table.index(res), pos] += 1
    pseudocount = 0.8
    denom = float(valid) + pseudocount
    if denom <= 0:
        return pfm_mat
    ppm_mat = (pfm_mat + pseudocount / 4) / denom
    return ppm_mat

def seq_feature(pro_seq):
    """Extract sequence features for protein"""
    pro_hot = np.zeros((len(pro_seq), len(pro_res_table)))
    pro_property = np.zeros((len(pro_seq), 12))
    for i in range(len(pro_seq)):
        if pro_seq[i] in pro_res_table:
            pro_hot[i,] = one_of_k_encoding(pro_seq[i], pro_res_table)
            pro_property[i,] = residue_features(pro_seq[i])
        else:
            pro_hot[i,] = one_of_k_encoding('X', pro_res_table)
            pro_property[i,] = residue_features('X')
    return np.concatenate((pro_hot, pro_property), axis=1)

def target_feature(aln_file, pro_seq):
    pssm = PSSM_calculation(aln_file, pro_seq)
    other_feature = seq_feature(pro_seq)
    return np.concatenate((np.transpose(pssm, (1, 0)), other_feature), axis=1)

def target_to_feature(target_key, target_sequence, aln_dir):
    """Extract features for target protein"""
    aln_file = os.path.join(aln_dir, target_key + '.aln')
    feature = target_feature(aln_file, target_sequence)
    return feature

def valid_target(key, dataset):
    """Check if target has required files"""
    contact_dir = f'data/{dataset}/pconsc4'
    aln_dir = f'data/{dataset}/aln'
    pocket_dir = f'data/{dataset}/pocket'
    contact_file = os.path.join(contact_dir, key + '.npy')
    aln_file = os.path.join(aln_dir, key + '.aln')
    pocket_file = os.path.join(pocket_dir, key + '.json')
    return os.path.exists(contact_file) and os.path.exists(aln_file) and os.path.exists(pocket_file)

class ProteinTokenizer:
    """Protein sequence tokenizer for SPEACER model"""

    def __init__(self, max_length=None):
        if max_length is None:
            max_length = config.data.PROTEIN_MAX_LENGTH
        self.vocab = config.data.PROTEIN_VOCAB
        self.char_to_idx = {char: idx for idx, char in enumerate(self.vocab)}
        self.max_length = max_length
        self.vocab_size = len(self.vocab)

    def encode(self, sequence):
        sequence = sequence.upper()
        ids = [self.char_to_idx.get(aa, 1) for aa in sequence[:self.max_length]]
        if len(ids) < self.max_length:
            ids += [0] * (self.max_length - len(ids))
        else:
            ids = ids[:self.max_length]
        return torch.tensor(ids, dtype=torch.long)

def target_to_graph_pyg(target_key, target_sequence, contact_dir, aln_dir, dataset, pocket_dir):
    max_len = config.data.PROTEIN_MAX_LENGTH
    TOPK = 32
    seq_full = str(target_sequence)
    L_full = len(seq_full)
    pocket_file = os.path.join(pocket_dir, target_key + '.json')
    try:
        with open(pocket_file, 'r') as f:
            p = json.load(f)
    except Exception:
        p = {}
    all_pos = []
    for residues in p.values():
        for x in residues:
            try:
                pos = int(x)
            except Exception:
                continue
            if 0 <= pos < L_full:
                all_pos.append(pos)
    start, end = find_densest_window(all_pos, L_full, max_len)
    seq_window = seq_full[start:end]
    target_size_res = len(seq_window)
    target_edge_index = []
    contact_file = os.path.join(contact_dir, target_key + '.npy')
    try:
        contact_map = np.load(contact_file)
        contact_map = contact_map[start:end, start:end]
        contact_map = contact_map + np.eye(contact_map.shape[0])
        index_row, index_col = np.where(contact_map >= config.data.CONTACT_THRESHOLD)
        for i, j in zip(index_row, index_col):
            target_edge_index.append([int(i), int(j)])
    except Exception as e:
        print(f'Error loading contact map for {target_key}: {e}. Using self-loops.')
        for i in range(target_size_res):
            target_edge_index.append([i, i])
    target_edge_index = np.array(target_edge_index, dtype=np.int64)
    orig_target_edge_index = target_edge_index.copy()
    feat_full = target_to_feature(target_key, seq_full, aln_dir)
    target_feature = feat_full[start:end]
    is_stub = np.zeros(target_feature.shape[0], dtype=np.int64)
    pocket_list = []
    for pocket_id, residues in p.items():
        raw = []
        for x in residues:
            try:
                raw.append(int(x))
            except Exception:
                continue
        p_pos = [pos - start for pos in raw if start <= pos < end]
        p_pos = [pos for pos in p_pos if 0 <= pos < target_size_res]
        if len(p_pos) == 0:
            continue
        p_pos = sorted(set(p_pos))
        pocket_list.append((pocket_id, p_pos))
    pocket_list.sort(key=lambda kv: len(kv[1]), reverse=True)
    pocket_list = pocket_list[:TOPK]
    for pocket_id, p_pos in pocket_list:
        stub_feature = np.zeros((1, target_feature.shape[1]), dtype=target_feature.dtype)
        stub_idx = target_feature.shape[0]
        target_feature = np.concatenate((target_feature, stub_feature), axis=0)
        is_stub = np.concatenate((is_stub, [1]), axis=0)
        new_edges = []
        for pos in p_pos:
            new_edges.append([pos, stub_idx])
            new_edges.append([stub_idx, pos])
        target_edge_index = np.concatenate((target_edge_index, np.array(new_edges, dtype=np.int64)), axis=0)
    target_size = target_feature.shape[0]
    return (target_size, target_feature, target_edge_index, is_stub, orig_target_edge_index, start)

class SPEACERDataset(Dataset):

    def __init__(self, csv_file, smile_graph, target_graph, tokenizer):
        self.df = pd.read_csv(csv_file)
        self.smile_graph = smile_graph
        self.target_graph = target_graph
        self.tokenizer = tokenizer
        self.compound_smiles = list(self.df['compound_iso_smiles'])
        self.target_sequences = list(self.df['target_sequence'])
        self.target_keys = list(self.df['target_key'])
        self.affinities = list(self.df['affinity'])
        self.dataset_name = config.data.DATASET
        self.contact_dir = f'data/{self.dataset_name}/pconsc4'
        self.aln_dir = f'data/{self.dataset_name}/aln'
        self.pocket_dir = f'data/{self.dataset_name}/pocket'

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        smile = self.compound_smiles[idx]
        sequence = self.target_sequences[idx]
        target_key = self.target_keys[idx]
        affinity = self.affinities[idx]
        if smile in self.smile_graph:
            d_x, d_ei, d_ew = self.smile_graph[smile]
        else:
            print('MISS:', smile)
            res = smile_to_graph_pyg(smile)
            if res is None:
                res = self._get_dummy_drug()
            d_x, d_ei, d_ew = res
        if target_key in self.target_graph:
            pack = self.target_graph[target_key]
            if len(pack) == 6:
                p_size, p_feat_np, p_edge_idx_np, p_is_stub_np, p_orig_edge_idx_np, p_start = pack
            else:
                p_size, p_feat_np, p_edge_idx_np, p_is_stub_np, p_orig_edge_idx_np = pack
                p_start = 0
        else:
            print('MISS:', target_key)
            res = target_to_graph_pyg(target_key, sequence, self.contact_dir, self.aln_dir, self.dataset_name, self.pocket_dir)
            if res is None:
                res = self._get_dummy_protein(len(sequence))
                p_start = 0
            else:
                p_size, p_feat_np, p_edge_idx_np, p_is_stub_np, p_orig_edge_idx_np, p_start = res
        p_x = torch.tensor(p_feat_np, dtype=torch.float)
        if p_edge_idx_np.size > 0:
            p_edge_index = torch.tensor(p_edge_idx_np.T, dtype=torch.long)
        else:
            p_edge_index = torch.zeros((2, 0), dtype=torch.long)
        if p_orig_edge_idx_np.size > 0:
            p_orig_edge_index = torch.tensor(p_orig_edge_idx_np.T, dtype=torch.long)
        else:
            p_orig_edge_index = torch.zeros((2, 0), dtype=torch.long)
        p_is_stub = torch.tensor(p_is_stub_np, dtype=torch.long)
        max_len = self.tokenizer.max_length
        seq_window = sequence[p_start:p_start + max_len]
        protein_ids = self.tokenizer.encode(seq_window)
        data = PairData(x=d_x, edge_index=d_ei, edge_weight=d_ew, protein_x=p_x, protein_edge_index=p_edge_index, orig_protein_edge_index=p_orig_edge_index, protein_is_stub=p_is_stub, protein_ids=protein_ids, y=torch.tensor([float(affinity)], dtype=torch.float))
        return data

    def _get_dummy_drug(self):
        x = torch.zeros((1, 78), dtype=torch.float)
        ei = torch.zeros((2, 1), dtype=torch.long)
        ew = torch.ones(1, dtype=torch.float)
        return (x, ei, ew)

    def _get_dummy_protein(self, length):
        feature_dim = 54
        p_size = length
        p_feat_np = np.zeros((length, feature_dim), dtype=np.float32)
        dummy_edge_idx = np.array([[i, i] for i in range(length)], dtype=np.int64)
        p_edge_idx_np = dummy_edge_idx.copy()
        p_is_stub_np = np.zeros(length, dtype=np.int64)
        p_orig_edge_idx_np = dummy_edge_idx.copy()
        return (p_size, p_feat_np, p_edge_idx_np, p_is_stub_np, p_orig_edge_idx_np)

def load_raw_data(datasets=None):
    if datasets is None:
        datasets = [config.data.DATASET]
    print('Loading raw data from DTA format...')
    smile_graph = {}
    print('Precomputing drug graphs (PyG)...')
    all_drugs = set()
    for dataset in datasets:
        try:
            ligands = json.load(open(f'data/{dataset}/ligands_can.txt'), object_pairs_hook=OrderedDict)
            for d in ligands.keys():
                mol = Chem.MolFromSmiles(ligands[d])
                if mol is None:
                    continue
                lg = Chem.MolToSmiles(mol, isomericSmiles=True)
                all_drugs.add(lg)
        except Exception as e:
            print(f'Error loading ligands for dataset {dataset}: {e}')
            continue
    smile_graph = {}
    for smile in tqdm(list(all_drugs), desc='Drugs'):
        try:
            res = smile_to_graph_pyg(smile)
            if res is not None:
                smile_graph[smile] = res
        except Exception as e:
            pass
    target_graph = {}
    dataset_name = datasets[0]
    print(f'Precomputing protein graphs (PyG) for dataset: {dataset_name}...')
    contact_dir = f'data/{dataset_name}/pconsc4'
    aln_dir = f'data/{dataset_name}/aln'
    pocket_dir = f'data/{dataset_name}/pocket'
    try:
        proteins_dict = json.load(open(f'data/{dataset_name}/proteins.txt'), object_pairs_hook=OrderedDict)
        valid_targets = [key for key in proteins_dict.keys() if valid_target(key, dataset_name)]
        print(f'Found {len(valid_targets)}valid targets out of {len(proteins_dict)}.')
        for key in tqdm(valid_targets, desc='Proteins'):
            try:
                seq = proteins_dict[key]
                protein_components = target_to_graph_pyg(key, seq, contact_dir, aln_dir, dataset_name, pocket_dir)
                target_graph[key] = protein_components
            except Exception as e:
                pass
    except FileNotFoundError:
        print(f'Error: proteins.txt not found in data/{dataset_name}/')
    return (smile_graph, target_graph)
