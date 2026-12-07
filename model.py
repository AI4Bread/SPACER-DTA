"""
SPEACER Model - Main Model Architecture
Drug–target affinity prediction model
Integrated model combining S3GCL spectral filters, enhanced protein encoding, and multi-level contrastive learning
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from config import config
from ChebnetII_pro import ChebnetII_prop
from torch_geometric.nn import global_mean_pool
from torch_geometric.utils import to_dense_batch
from torch_geometric.nn import GCNConv

class GCNLayer(nn.Module):
    """Graph Convolutional Layer """

    def __init__(self, in_features, out_features):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.reset_parameters()
        if self.linear.bias is not None:
            nn.init.zeros_(self.linear.bias)

    def reset_parameters(self):
        """Initialize parameters using Xavier uniform"""
        nn.init.xavier_uniform_(self.linear.weight)
        if self.linear.bias is not None:
            nn.init.zeros_(self.linear.bias)

    def forward(self, x, edge_index, edge_weight):
        """
        Args:
            x: [Total_Nodes, In_Dim]
            edge_index: [2, Total_Edges]
            edge_weight: [Total_Edges] (Normalized values)
        """
        N = x.size(0)
        x_float = x.float()
        edge_weight_float = edge_weight.float()
        adj = torch.sparse_coo_tensor(edge_index, edge_weight_float, (N, N), device=x.device)
        out = torch.sparse.mm(adj, x_float)
        out = self.linear(out)
        return out

class GlobalAttentionPooling(nn.Module):
    """
    Global Attention Pooling with Mask handling.
    Logic: Linear -> Mask -> Softmax -> Batch Matrix Multiplication
    """

    def __init__(self, input_dim):
        super().__init__()
        self.attn_linear = nn.Linear(input_dim, 1)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.attn_linear.weight)
        if self.attn_linear.bias is not None:
            nn.init.zeros_(self.attn_linear.bias)

    def forward(self, x, mask=None):
        """
        Args:
            x: Node features [Batch, N, D]
            mask: Boolean mask [Batch, N] (True=Valid Node, False=Padding)
        Returns:
            graph_global: [Batch, D]
        """
        scores = self.attn_linear(x).squeeze(-1)
        if mask is not None:
            bool_mask = mask.bool()
            scores = scores.masked_fill(~bool_mask, float('-inf'))
        attn_weights = F.softmax(scores, dim=1)
        graph_global = torch.bmm(attn_weights.unsqueeze(1), x).squeeze(1)
        return graph_global

class MLPProjector(nn.Module):
    """MLP projection head for contrastive learning"""

    def __init__(self, input_dim, output_dim, num_layers):
        super().__init__()
        self.linears = nn.ModuleList()
        if num_layers == 1:
            self.linears.append(nn.Linear(input_dim, output_dim))
        else:
            self.linears.append(nn.Linear(input_dim, output_dim))
            for _ in range(num_layers - 2):
                self.linears.append(nn.Linear(output_dim, output_dim))
            self.linears.append(nn.Linear(output_dim, output_dim))
        self.activation = nn.LeakyReLU()
        self.num_layers = num_layers
        self.reset_parameters()

    def reset_parameters(self):
        """Initialize all linear layers"""
        for layer in self.linears:
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        """Forward pass with activation for all but last layer"""
        for i, linear in enumerate(self.linears):
            x = linear(x)
            if i < self.num_layers - 1:
                x = self.activation(x)
        return x

class DrugEncoder(nn.Module):
    """Drug Encoder - Graph encoder with spectral contrastive views"""

    def __init__(self):
        super().__init__()
        cfg = config.model.DrugEncoder
        self.gcn_layers = nn.ModuleList()
        self.gcn_layers.append(GCNLayer(config.data.ATOM_FEAT_DIM, cfg.HIDDEN_DIM))
        for _ in range(cfg.NUM_LAYERS - 1):
            self.gcn_layers.append(GCNLayer(cfg.HIDDEN_DIM, cfg.HIDDEN_DIM))
        self.cheb_high = ChebnetII_prop(K=cfg.CHEB_K)
        self.cheb_low = ChebnetII_prop(K=cfg.CHEB_K)
        self.activation = nn.LeakyReLU()
        self.dropout = nn.Dropout(cfg.DROPOUT_RATE)
        if cfg.USE_MLP_PROJECTOR and cfg.NUM_MLP_LAYERS > 0:
            self.mlp_projector = MLPProjector(input_dim=cfg.HIDDEN_DIM, output_dim=cfg.HIDDEN_DIM, num_layers=cfg.NUM_MLP_LAYERS)
        else:
            self.mlp_projector = None
        self.reset_parameters()

    def reset_parameters(self):
        """Initialize all submodules"""
        for layer in self.gcn_layers:
            if hasattr(layer, 'reset_parameters'):
                layer.reset_parameters()
        if hasattr(self.cheb_high, 'reset_parameters'):
            self.cheb_high.reset_parameters()
        if hasattr(self.cheb_low, 'reset_parameters'):
            self.cheb_low.reset_parameters()
        if self.mlp_projector is not None:
            self.mlp_projector.reset_parameters()

    def forward(self, batch_data):
        """
        Forward pass for drug encoder (PyG Version)
        Args:
            batch_data: PyG PairData Batch object
        """
        x = batch_data.x
        edge_index = batch_data.edge_index
        edge_weight = batch_data.edge_weight
        batch_idx = batch_data.batch
        h = x
        for i, gcn_layer in enumerate(self.gcn_layers):
            h = gcn_layer(h, edge_index, edge_weight)
            if i < len(self.gcn_layers) - 1:
                h = self.activation(h)
                h = self.dropout(h)
        z_high_2d = self.cheb_high(h, edge_index, edge_weight=edge_weight, highpass=True)
        z_low_2d = self.cheb_low(h, edge_index, edge_weight=edge_weight, highpass=False)
        graph_embed = global_mean_pool(h, batch_idx)
        z_high = global_mean_pool(z_high_2d, batch_idx)
        z_low = global_mean_pool(z_low_2d, batch_idx)
        if self.mlp_projector is not None:
            z_high = self.mlp_projector(z_high)
            z_low = self.mlp_projector(z_low)
        return (graph_embed, z_high, z_low)

class EnhancedProteinEncoder(nn.Module):
    """Enhanced Protein Encoder with cross-attention fusion"""

    def __init__(self):
        super().__init__()
        cfg = config.model.ProteinEncoder
        h_dim = cfg.HIDDEN_DIM
        self.sequence_node_encoder = ProteinSequenceNodeEncoder()
        self.graph_node_encoder = ProteinGraphNodeEncoder()
        self.cross_attention = MultiHeadCrossAttention(d_model=h_dim, n_heads=cfg.CROSS_ATTENTION_HEADS, dropout=cfg.CROSS_ATTENTION_DROPOUT)
        self.graph_pooling = GlobalAttentionPooling(input_dim=h_dim)
        self.seq_pooling = GlobalAttentionPooling(input_dim=h_dim)
        self.fusion_layer = nn.Sequential(nn.Linear(h_dim * 3, h_dim), nn.LeakyReLU(0.01), nn.Dropout(cfg.CNN_DROPOUT))

    def forward(self, protein_ids, protein_x, edge_index, orig_edge_index, batch_idx, protein_is_stub):
        """Enhanced forward pass with cross-attention fusion"""
        max_len = config.data.PROTEIN_MAX_LENGTH
        if protein_ids.dim() == 1:
            if protein_ids.size(0) % max_len == 0:
                batch_size = protein_ids.size(0) // max_len
                protein_ids = protein_ids.view(batch_size, max_len)
            else:
                raise ValueError(f'protein_ids dimension error: size {protein_ids.size()}not divisible by {max_len}')
        seq_node_features = self.sequence_node_encoder(protein_ids)
        graph_node_dense, graph_mask, graph_stub_mask = self.graph_node_encoder(protein_x, edge_index, orig_edge_index, batch_idx, protein_is_stub)
        kv_mask = graph_mask & graph_stub_mask
        has_stub = kv_mask.any(dim=1)
        kv_mask = torch.where(has_stub.unsqueeze(1), kv_mask, graph_mask)
        cross_output = self.cross_attention(query=seq_node_features, key=graph_node_dense, value=graph_node_dense, mask=kv_mask)
        seq_mask = protein_ids != 0
        seq_global_old = self.seq_pooling(seq_node_features, seq_mask)
        cross_global = self.seq_pooling(cross_output, seq_mask)
        graph_global_all = self.graph_pooling(graph_node_dense, graph_mask)
        fused_embed = torch.cat([graph_global_all, cross_global, seq_global_old], dim=-1)
        final_protein_embed = self.fusion_layer(fused_embed)
        graph_global_old = graph_global_all
        return (final_protein_embed, seq_global_old, graph_global_old)

class ProteinSequenceNodeEncoder(nn.Module):

    def __init__(self):
        super().__init__()
        cfg = config.model.ProteinEncoder
        self.max_seq_len = config.data.PROTEIN_MAX_LENGTH
        self.embedding = nn.Embedding(config.data.PROTEIN_VOCAB_SIZE, cfg.EMBED_DIM, padding_idx=0)
        num_convs = len(cfg.KERNEL_SIZES)
        conv_output_dim = cfg.HIDDEN_DIM // num_convs
        self.convs = nn.ModuleList([nn.Conv1d(cfg.EMBED_DIM, conv_output_dim, kernel_size=k, padding=k // 2) for k in cfg.KERNEL_SIZES])
        self.dropout = nn.Dropout(cfg.CNN_DROPOUT)
        self.activation = nn.LeakyReLU(0.01)

    def forward(self, protein_ids):
        if protein_ids.dim() == 1 and protein_ids.size(0) % self.max_seq_len == 0:
            B = protein_ids.size(0) // self.max_seq_len
            L = self.max_seq_len
            protein_ids = protein_ids.view(B, L)
        elif protein_ids.dim() < 2:
            raise IndexError(f'ProteinSequenceNodeEncoder received a tensor with dimensions < 2: {protein_ids.shape}. Data Loader issue.')
        x = self.embedding(protein_ids)
        x = x.transpose(1, 2)
        conv_outputs = []
        for conv in self.convs:
            h = conv(x)
            h = self.activation(h)
            conv_outputs.append(h)
        x = torch.cat(conv_outputs, dim=1)
        x = x.transpose(1, 2)
        x = self.dropout(x)
        return x

class ProteinGraphNodeEncoder(nn.Module):

    def __init__(self):
        super().__init__()
        cfg = config.model.ProteinEncoder
        self.protein_feat_dim = cfg.PROTEIN_FEAT_DIM
        self.mid_dim = 128
        self.hidden_dim = cfg.HIDDEN_DIM
        self.conv1 = GCNConv(self.protein_feat_dim, self.mid_dim, normalize=True)
        self.norm1 = nn.LayerNorm(self.mid_dim)
        self.conv2 = GCNConv(self.mid_dim, self.mid_dim, normalize=True)
        self.norm2 = nn.LayerNorm(self.mid_dim)
        self.conv3 = GCNConv(self.mid_dim, self.hidden_dim, normalize=True)
        self.activation = nn.LeakyReLU(0.01)
        self.dropout = nn.Dropout(cfg.GCN_DROPOUT)

    def forward(self, x, edge_index, orig_edge_index, batch_idx, protein_is_stub):
        h = self.conv1(x, orig_edge_index)
        h = self.norm1(h)
        h_clean = self.activation(h)
        h_res = h_clean
        h = self.dropout(h_clean)
        h = self.conv2(h, orig_edge_index)
        h = self.norm2(h)
        h = h + h_res
        h = self.activation(h)
        h = self.dropout(h)
        h = self.conv3(h, edge_index)
        h = self.activation(h)
        node_feats_3d, mask = to_dense_batch(h, batch_idx)
        stub_dense, _ = to_dense_batch(protein_is_stub.float().unsqueeze(-1), batch_idx)
        stub_mask = stub_dense.squeeze(-1) > 0.5
        return (node_feats_3d, mask, stub_mask)

class MultiHeadCrossAttention(nn.Module):

    def __init__(self, d_model=256, n_heads=8, dropout=0.1):
        super().__init__()
        assert d_model % n_heads == 0, 'd_model must be divisible by n_heads'
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)
        self.dropout_p = dropout

    def forward(self, query, key, value, mask=None):
        """
        Args:
            query: [batch, seq_len, d_model]
            key, value: [batch, num_nodes, d_model]
        """
        batch_size, seq_len, _ = query.size()
        _, num_nodes, _ = key.size()
        Q = self.w_q(query).view(batch_size, seq_len, self.n_heads, self.d_k)
        K = self.w_k(key).view(batch_size, num_nodes, self.n_heads, self.d_k)
        V = self.w_v(value).view(batch_size, num_nodes, self.n_heads, self.d_k)
        Q = Q.transpose(1, 2)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        attn_mask = None
        if mask is not None:
            mask_expanded = mask.view(batch_size, 1, 1, num_nodes)
            attn_mask = torch.zeros_like(mask_expanded, dtype=query.dtype)
            attn_mask = attn_mask.masked_fill(mask_expanded == 0, float('-inf'))
        attn_output = F.scaled_dot_product_attention(Q, K, V, attn_mask=attn_mask, dropout_p=self.dropout_p if self.training else 0.0, is_causal=False)
        attn_output = attn_output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        output = self.w_o(attn_output)
        return output

class ContrastiveLoss(nn.Module):
    """Generic contrastive loss with temperature scaling"""

    def __init__(self, temperature=0.5):
        super().__init__()
        self.temperature = temperature

    def forward(self, z1, z2):
        """
        Compute contrastive loss between two sets of embeddings
        
        Args:
            z1, z2: Normalized feature vectors [batch_size, feature_dim]
        Returns:
            loss: Contrastive loss value
        """
        batch_size = z1.size(0)
        z1 = F.normalize(z1, dim=-1)
        z2 = F.normalize(z2, dim=-1)
        sim_matrix = torch.mm(z1, z2.t()) / self.temperature
        labels = torch.arange(batch_size, device=z1.device)
        loss = F.cross_entropy(sim_matrix, labels)
        return loss

class S3GCLContrastiveLoss(nn.Module):
    """
    S3GCL Contrastive Loss - between all-pass and high/low-pass filters (no noise)
    Completely from S3 model
    """

    def __init__(self, temperature=0.5, gamma=0.5):
        super().__init__()
        self.temperature = temperature
        self.gamma = config.contrastive.S3GCL.GAMMA
        self.contrastive_loss = ContrastiveLoss(temperature)

    def forward(self, all_pass, high_pass, low_pass):
        """
        Compute S3GCL contrastive loss
        
        Args:
            all_pass: All-pass filtered embeddings [batch_size, hidden_dim]
            high_pass: High-pass filtered embeddings [batch_size, hidden_dim]  
            low_pass: Low-pass filtered embeddings [batch_size, hidden_dim]
        Returns:
            total_loss: Combined contrastive loss
            loss_details: Dictionary with individual loss components
        """
        loss_high = self.contrastive_loss(all_pass, high_pass)
        loss_low = self.contrastive_loss(all_pass, low_pass)
        total_loss = (1.0 - self.gamma) * loss_high + self.gamma * loss_low
        loss_details = {'s3gcl_high': loss_high, 's3gcl_low': loss_low}
        return (total_loss, loss_details)

class ProjectionMLP(nn.Module):
    """Projection head for contrastive learning """

    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.LeakyReLU(0.01), nn.Linear(hidden_dim, output_dim))
        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights for stable training"""
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, x):
        """Forward pass with L2 normalization"""
        return F.normalize(self.mlp(x), dim=-1)

class PredictionHead(nn.Module):
    """MLP for affinity prediction """

    def __init__(self):
        super().__init__()
        cfg = config.model.Fusion
        layers = []
        in_dim = cfg.DRUG_OUT_DIM + cfg.PROTEIN_OUT_DIM
        for h_dim in cfg.FUSION_HIDDEN_DIMS:
            linear = nn.Linear(in_dim, h_dim)
            nn.init.xavier_uniform_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.extend([linear, nn.LeakyReLU(0.01), nn.Dropout(cfg.FUSION_DROPOUT)])
            in_dim = h_dim
        self.output_layer = nn.Linear(in_dim, 1)
        nn.init.xavier_uniform_(self.output_layer.weight, gain=1.0)
        nn.init.constant_(self.output_layer.bias, 0.0)
        layers.append(self.output_layer)
        self.mlp = nn.Sequential(*layers)

    def forward(self, x):
        """Forward pass for affinity prediction"""
        return self.mlp(x).squeeze(-1)

class SPEACERModel(nn.Module):
    """
    SPEACER: Drug–target affinity prediction model
    Integrates S3GCL spectral filters, enhanced protein encoding, and multi-level contrastive learning
    """

    def __init__(self):
        super().__init__()
        self.drug_encoder = DrugEncoder()
        self.protein_encoder = EnhancedProteinEncoder()
        cfg = config.model.Projection
        self.protein_seq_projection = ProjectionMLP(config.model.ProteinEncoder.HIDDEN_DIM, cfg.PROTEIN_PROJ_HIDDEN, cfg.PROTEIN_PROJ_OUTPUT)
        self.protein_graph_projection = ProjectionMLP(config.model.ProteinEncoder.HIDDEN_DIM, cfg.PROTEIN_PROJ_HIDDEN, cfg.PROTEIN_PROJ_OUTPUT)
        self.prediction_head = PredictionHead()
        contrast_cfg = config.contrastive
        self.s3gcl_loss = S3GCLContrastiveLoss(temperature=contrast_cfg.S3GCL.TEMPERATURE)
        self.protein_contrastive_loss = ContrastiveLoss(temperature=contrast_cfg.ProteinCL.TEMPERATURE)
        self.alpha_s3gcl = contrast_cfg.S3GCL.ALPHA_S3GCL
        self.alpha_protein = contrast_cfg.ProteinCL.ALPHA_PROTEIN

    def reset_parameters(self):
        """Initialize all model parameters"""
        for module in self.children():
            if hasattr(module, 'reset_parameters'):
                module.reset_parameters()

        def _init_weights(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.apply(_init_weights)

    def forward(self, batch):
        """Predict affinities from a PyG batch. See README.md for required tensor fields."""
        drug_embed, z_high, z_low = self.drug_encoder(batch)
        if hasattr(batch, 'protein_x_batch'):
            prot_batch_idx = batch.protein_x_batch
        elif hasattr(batch, 'protein_batch'):
            prot_batch_idx = batch.protein_batch
        else:
            raise RuntimeError("Missing protein_x_batch. Set follow_batch=['protein_x'] on the DataLoader.")
        protein_embed, seq_embed, graph_embed = self.protein_encoder(batch.protein_ids, batch.protein_x, batch.protein_edge_index, batch.orig_protein_edge_index, prot_batch_idx, batch.protein_is_stub)
        pair_embed = torch.cat([drug_embed, protein_embed], dim=-1)
        predictions = self.prediction_head(pair_embed)
        outputs = {'predictions': predictions, 'drug_embed': drug_embed, 'protein_embed': protein_embed, 'spectral_views': {'all_pass': drug_embed, 'high_pass': z_high, 'low_pass': z_low}, 'protein_views': {'sequence': seq_embed, 'graph': graph_embed}}
        return outputs

    def compute_losses(self, outputs, targets):
        """
        Compute all losses for SPEACER model (S3GCL style)
        
        Args:
            outputs: Output from forward pass
            targets: Ground truth affinities [batch_size]
        """
        losses = {}
        mse_loss = F.mse_loss(outputs['predictions'], targets)
        losses['mse'] = mse_loss
        s3gcl_loss, s3gcl_details = self.s3gcl_loss(outputs['spectral_views']['all_pass'], outputs['spectral_views']['high_pass'], outputs['spectral_views']['low_pass'])
        losses['s3gcl'] = s3gcl_loss
        losses.update(s3gcl_details)
        protein_cl_loss = self.protein_contrastive_loss(self.protein_seq_projection(outputs['protein_views']['sequence']), self.protein_graph_projection(outputs['protein_views']['graph']))
        losses['protein_cl'] = protein_cl_loss
        total_loss = mse_loss + self.alpha_s3gcl * s3gcl_loss + self.alpha_protein * protein_cl_loss
        losses['total'] = total_loss
        return losses

def create_speacer_model():
    """Create and initialize SPEACER model with proper weight initialization"""
    model = SPEACERModel()
    total_params = count_parameters(model)
    print(f'SPEACER Model created with {total_params:,} parameters')
    return model

def count_parameters(model):
    """Count trainable parameters in model"""
    return sum((p.numel() for p in model.parameters() if p.requires_grad))
