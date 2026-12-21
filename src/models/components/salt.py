"""SAL-T (Spatially Aware Linear Transformer, SAL-T4HEP) = the clustered Linformer with spatial
partitioning of keys and values (cluster_E, cluster_F) and the convolution over attention scores.

This is ``LinformerClassifier`` with those switches on by default; see linformer.py for the
architecture, the padding-mask handling and what "spatial" partitioning means for COLLIDE-2V
token order. Defaults follow SAL-T4HEP/README.md (d_model 16, d_ff 16, 4 heads, proj_dim 4);
conv_filter_heights defaults to what scripts/train_linformer.py passes ([1, 3, 5] for one layer,
[1, 3, 5, 7, 9] for more).
"""
from typing import List, Optional

from .linformer import LinformerClassifier


class SALT(LinformerClassifier):
    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        seq_len: Optional[int] = None,
        d_model: int = 16,
        d_ff: int = 16,
        num_heads: int = 4,
        proj_dim: int = 4,
        num_layers: int = 1,
        cluster_E: bool = True,
        cluster_F: bool = True,
        share_EF: bool = False,
        convolution: bool = True,
        conv_filter_heights: Optional[List[int]] = None,
        vertical_stride: int = 1,
        aggregation: str = "max",
        use_layer_norm: bool = False,
        ffn_activation: str = "relu",
    ):
        super().__init__(in_dim, num_classes, seq_len, d_model, d_ff, num_heads, proj_dim, num_layers,
                         cluster_E, cluster_F, share_EF, convolution, conv_filter_heights,
                         vertical_stride, aggregation, use_layer_norm, ffn_activation)
