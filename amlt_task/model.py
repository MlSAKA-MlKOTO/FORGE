
from dgl.data.graph_serialize import save_graphs
import torch.nn.functional as F
import dgl
import random
from dgl.nn.pytorch.conv import RelGraphConv
from torch import nn
import torch

class WeightAndSumDynamicMask(nn.Module):
    def __init__(self, in_feats):
        super(WeightAndSumDynamicMask, self).__init__()
        self.in_feats = in_feats
        self.atom_weighting = nn.Sequential(
            nn.Linear(in_feats, 1),  # 输出单通道权重
            nn.Sigmoid()
        )
    
    def forward(self, g:dgl.DGLGraph, feats,smask_feats):
        """
        Parameters
        ----------
        g : DGLGraph
            批量化的分子图。
        feats : FloatTensor of shape (N, in_feats)
            所有节点的特征。
        smasks : list of FloatTensor
            每个分子图的掩码矩阵，长度为 B, smasks[i] 形状为 (N_i, M_i)。

        Returns
        -------
        h_g_sum : list of FloatTensor
            每个分子的加权特征，形状为 [(M_i, in_feats) for i in range(B)]。
        """
        h_g_sums = []  # 用于存储每个分子图的加权特征
        with g.local_scope():
            g.ndata['h'] = feats  # 分配节点特征
            weight=self.atom_weighting(feats)
            g.ndata['w'] = weight  # 分配节点权重
            graphs = dgl.unbatch(g)  # 解开批量图为单个图的列表
            for graph,smask in zip(graphs,smask_feats):
                node_feats = graph.ndata['h']  # Shape: (N_i, in_feats)
                node_weight = graph.ndata['w'] # Shape: (N_i, 1)            
                # 扩展权重以匹配掩码的维度
                node_weight = (node_weight * smask).unsqueeze(-1)  # Shape: (N_i, M_i, 1)
                node_feats = node_feats.unsqueeze(1).expand(-1, smask.size(1), -1)  # Shape: (N_i, M_i, in_feats)
                
                # 加权求和
                graph.ndata['w'] = node_weight  # 权重 Shape: (N_i, M_i, 1)
                graph.ndata['h'] = node_feats  # 节点特征 Shape: (N_i, M_i, in_feats)
                
                # 针对每个掩码维度分别池化
                h_g_sum = dgl.readout_nodes(graph, 'h', op='sum', weight='w')[0]  # Shape: (M_i, in_feats)
                h_g_sums.append(h_g_sum)  # 将结果存入列表
        h_g_sums=torch.cat(h_g_sums,0) # Shape: (M, in_feats)
        return h_g_sums, weight


class RGCNLayer(nn.Module):
    """Single layer RGCN for updating node features
    Parameters
    ----------
    in_feats : int
        Number of input atom features
    out_feats : int
        Number of output atom features
    num_rels: int
        Number of bond type
    activation : activation function
        Default to be ReLU
    loop: bool:
        Whether to use self loop
        Default to be False
    residual : bool
        Whether to use residual connection, default to be True
    batchnorm : bool
        Whether to use batch normalization on the output,
        default to be True
    rgcn_drop_out : float
        The probability for dropout. Default to be 0., i.e. no
        dropout is performed.
    hyperbolic: str
        Riemannian Manifolds. Defalt: 'Poincare'
    """
    
    def __init__(self, in_feats, out_feats, num_rels=65, activation=F.relu, loop=False,
                 residual=True, batchnorm=True, rgcn_drop_out=0.5):
        super(RGCNLayer, self).__init__()
        
        self.activation = activation
        self.graph_conv_layer = RelGraphConv(in_feats, out_feats, num_rels=num_rels, regularizer='basis',
                                             num_bases=num_rels, bias=True, activation=activation,
                                             self_loop=loop, dropout=rgcn_drop_out)
        self.residual = residual
        if residual:
            self.res_connection = nn.Linear(in_feats, out_feats)
        
        self.bn = batchnorm
        if batchnorm:
            self.bn_layer = nn.BatchNorm1d(out_feats)
    
    def forward(self, bg, node_feats, etype, norm=None):
        """Update atom representations
        Parameters
        ----------
        bg : BatchedDGLGraph
            Batched DGLGraphs for processing multiple molecules in parallel
        node_feats : FloatTensor of shape (N, M1)
            * N is the total number of atoms in the batched graph
            * M1 is the input atom feature size, must match in_feats in initialization
        etype: int
            bond type
        norm: th.Tensor
            Optional edge normalizer tensor. Shape: :math:`(|E|, 1)`
        Returns
        -------
        new_feats : FloatTensor of shape (N, M2)
            * M2 is the output atom feature size, must match out_feats in initialization
        """
        new_feats = self.graph_conv_layer(bg, node_feats, etype, norm)
        if self.residual:
            res_feats = self.activation(self.res_connection(node_feats))
            new_feats = new_feats + res_feats
        if self.bn:
            new_feats = self.bn_layer(new_feats)
        # del res_feats
        # th.cuda.empty_cache()
        return new_feats


class BaseGNN(nn.Module):
    """HRGCN based predictor for multitask prediction on molecular graphs
    We assume each task requires to perform a binary classification.
    Parameters
    ----------
    gnn_out_feats : int
        Number of atom representation features after using GNN
    len_descriptors : int
        length of descriptors
    hyperbolic: str
        Riemannian Manifolds. Defalt: 'Poincare'
    rgcn_drop_out: float
        dropout rate for HRGCN layer
    n_tasks : int
        Number of prediction tasks
    classifier_hidden_feats : int
        Number of molecular graph features in hidden layers of the MLP Classifier
    dropout : float
        The probability for dropout. Default to be 0., i.e. no
        dropout is performed.
    return_weight: bool
        Wether to return atom weight defalt=False
    """
    
    def __init__(self, gnn_rgcn_out_feats, ffn_hidden_feats, device,ffn_dropout=0.25, classification=True):
        super(BaseGNN, self).__init__()
        self.classification = classification
        self.rgcn_gnn_layers = nn.ModuleList()
        self.readout = WeightAndSumDynamicMask(gnn_rgcn_out_feats)
        self.fc_layers1 = self.fc_layer(ffn_dropout, gnn_rgcn_out_feats, ffn_hidden_feats)
        self.fc_layers2 = self.fc_layer(ffn_dropout, ffn_hidden_feats, ffn_hidden_feats)
        self.fc_layers3 = self.fc_layer(ffn_dropout, ffn_hidden_feats, ffn_hidden_feats)
        self.predict = self.output_layer(ffn_hidden_feats, 1)
        self.device = device
    def forward(self, rgcn_bg,smask_feats): # rgcn_node_feats, rgcn_edge_feats, smask_feats
        """Multi-task prediction for a batch of molecules
        """
        rgcn_bg = rgcn_bg.to(self.device)
        smask_feats = [smask.float().to(self.device) for smask in smask_feats]
        # Update atom features with GNNs
        rgcn_node_feats = rgcn_bg.ndata['node'].float()
        rgcn_edge_feats = rgcn_bg.edata['edge'].float()

        for rgcn_gnn in self.rgcn_gnn_layers:
            rgcn_node_feats = rgcn_gnn(rgcn_bg, rgcn_node_feats, rgcn_edge_feats)
        # Compute molecule features from atom features and bond features
        graph_feats, weight = self.readout(rgcn_bg, rgcn_node_feats, smask_feats)
        h1 = self.fc_layers1(graph_feats)
        h2 = self.fc_layers2(h1)
        h3 = self.fc_layers3(h2)
        out = self.predict(h3).squeeze()
        if self.classification:
            out = F.sigmoid(out)
        return out, weight
    
    def fc_layer(self, dropout, in_feats, hidden_feats):
        return nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(in_feats, hidden_feats),
                nn.ReLU(),
                nn.BatchNorm1d(hidden_feats)
                )

    def output_layer(self, hidden_feats, out_feats):
        return nn.Sequential(
                nn.Linear(hidden_feats, out_feats)
                )


class RGCN(BaseGNN):
    """HRGCN based predictor for multitask prediction on molecular graphs
    We assume each task requires to perform a binary classification.
    Parameters
    ----------
    in_feats : int
        Number of input atom features
    Rgcn_hidden_feats : list of int
        rgcn_hidden_feats[i] gives the number of output atom features
        in the i+1-th HRGCN layer
    n_tasks : int
        Number of prediction tasks
    len_descriptors : int
        length of descriptors
    return_weight : bool
        Wether to return weight
    classifier_hidden_feats : int
        Number of molecular graph features in hidden layers of the MLP Classifier
    is_descriptor: bool
        Wether to use descriptor
    loop : bool
        Wether to use self loop
    gnn_drop_rate : float
        The probability for dropout of HRGCN layer. Default to be 0.5
    dropout : float
        The probability for dropout of MLP layer. Default to be 0.
    """
    
    def __init__(self, ffn_hidden_feats, rgcn_node_feats, rgcn_hidden_feats, rgcn_drop_out=0.25, ffn_dropout=0.25,
                 classification=True,device='cpu',**kwargs):
        super(RGCN, self).__init__(gnn_rgcn_out_feats=rgcn_hidden_feats[-1],
                                       ffn_hidden_feats=ffn_hidden_feats,
                                       ffn_dropout=ffn_dropout,
                                       classification=classification,
                                        device=device)                     
        for i in range(len(rgcn_hidden_feats)):
            rgcn_out_feats = rgcn_hidden_feats[i]
            self.rgcn_gnn_layers.append(RGCNLayer(rgcn_node_feats, rgcn_out_feats, loop=True,
                                                  rgcn_drop_out=rgcn_drop_out))
            rgcn_node_feats = rgcn_out_feats
        self.to(device)