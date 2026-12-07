"""Model, data and training configuration."""
import os
import json
import torch

class DataConfig:
    """Data loading and processing configuration for SPEACER model"""
    DATASET = 'davis'
    DATA_ROOT = 'data'
    PROCESSED_DATA_DIR = os.path.join(DATA_ROOT, 'processed', DATASET)
    ATOM_FEAT_DIM = 78
    ATOM_SYMBOLS = ['C', 'N', 'O', 'S', 'F', 'Si', 'P', 'Cl', 'Br', 'Mg', 'Na', 'Ca', 'Fe', 'As', 'Al', 'I', 'B', 'V', 'K', 'Tl', 'Yb', 'Sb', 'Sn', 'Ag', 'Pd', 'Co', 'Se', 'Ti', 'Zn', 'H', 'Li', 'Ge', 'Cu', 'Au', 'Ni', 'Cd', 'In', 'Mn', 'Zr', 'Cr', 'Pt', 'Hg', 'Pb', 'Unknown']
    ATOM_DEGREES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    ATOM_TOTAL_HS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    ATOM_IMPLICIT_VALENCES = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    PROTEIN_MAX_LENGTH = 1000
    PROTEIN_VOCAB = ['<PAD>', '<UNK>'] + list('ACDEFGHIKLMNPQRSTVWYXZ')
    PROTEIN_VOCAB_SIZE = len(PROTEIN_VOCAB)
    CONTACT_THRESHOLD = 0.5

class ModelConfig:
    """Model architecture configuration for SPEACER"""

    class DrugEncoder:
        """Drug encoder configuration - Spectral drug graph encoder"""
        HIDDEN_DIM = 256
        NUM_LAYERS = 3
        DROPOUT_RATE = 0.2
        CHEB_K = 3
        USE_MLP_PROJECTOR = True
        NUM_MLP_LAYERS = 2

    class ProteinEncoder:
        """Protein encoder configuration - Enhanced with cross-attention"""
        EMBED_DIM = 128
        HIDDEN_DIM = 256
        KERNEL_SIZES = [3, 5, 7, 9]
        CNN_DROPOUT = 0.2
        PROTEIN_FEAT_DIM = 54
        GCN_DROPOUT = 0.2
        CROSS_ATTENTION_HEADS = 8
        CROSS_ATTENTION_DROPOUT = 0.1

    class Fusion:
        """Fusion and prediction head configuration"""
        DRUG_OUT_DIM = 256
        PROTEIN_OUT_DIM = 256
        FUSION_HIDDEN_DIMS = [1024, 512, 256]
        FUSION_DROPOUT = 0.2

    class Projection:
        """Projection heads for contrastive learning"""
        PROTEIN_PROJ_HIDDEN = 256
        PROTEIN_PROJ_OUTPUT = 128

class ContrastiveConfig:
    """Contrastive learning configuration for SPEACER"""

    class S3GCL:
        """S3GCL spectral contrastive learning"""
        ALPHA_S3GCL = 0.4
        TEMPERATURE = 0.42
        GAMMA = 0.5

    class ProteinCL:
        """Protein-level contrastive learning"""
        ALPHA_PROTEIN = 0.3
        TEMPERATURE = 0.42

class TrainingConfig:
    """Training procedure configuration for SPEACER"""
    NUM_EPOCHS = 150
    BATCH_SIZE = 256
    GRAD_ACCUMULATION_STEPS = 1
    LEARNING_RATE = 0.0003
    WEIGHT_DECAY = 1e-05
    USE_SCHEDULER = True
    SCHEDULER_TYPE = 'cosine'
    SCHEDULER_PATIENCE = 10
    SCHEDULER_FACTOR = 0.5
    SCHEDULER_T0 = 10
    SCHEDULER_TMULT = 2
    SCHEDULER_MIN_LR = 1e-06
    USE_GRAD_CLIP = True
    GRAD_CLIP_VALUE = 1.0

class LoggingConfig:
    """Logging and output configuration for SPEACER"""
    OUTPUT_ROOT = 'SPEACER_output'
    LOG_SAVE_DIR = os.path.join(OUTPUT_ROOT, 'logs')
    PLOT_DPI = 300

class DeviceConfig:
    """Hardware and performance configuration for SPEACER"""
    CUDA_DEVICE = 'cuda:0'
    DEVICE = torch.device(CUDA_DEVICE)
    NUM_WORKERS = 4
    SEED = 42

class SPEACERConfig:
    def __init__(self):
        self.data = DataConfig()
        self.model = ModelConfig()
        self.contrastive = ContrastiveConfig()
        self.training = TrainingConfig()
        self.logging = LoggingConfig()
        self.device = DeviceConfig()

    def to_dict(self):
        def convert(obj):
            if isinstance(obj, torch.device):
                return str(obj)
            if isinstance(obj, (str, int, float, bool, list, dict)) or obj is None:
                return obj
            result = {}
            for key in dir(obj):
                if key.startswith('_'):
                    continue
                value = getattr(obj, key)
                if isinstance(value, type) or not callable(value):
                    result[key] = convert(value)
            return result
        return {key: convert(value) for key, value in vars(self).items()}

    def save(self, filepath):
        with open(filepath, 'w') as handle:
            json.dump(self.to_dict(), handle, indent=2)


config = SPEACERConfig()
