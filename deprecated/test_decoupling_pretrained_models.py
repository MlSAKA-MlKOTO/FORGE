"""
Test fragment contribution decoupling across different pre-trained molecular models.

This script evaluates whether the ECFP2-based environment grouping can decouple
fragment contributions across various state-of-the-art pre-trained models:

1. GraphMVP - 2D/3D contrastive learning (ICLR 2022)
2. MolCLR - Molecular contrastive learning
3. GEM - Geometry-enhanced molecular representation
4. KPGT - Knowledge-guided pre-training
5. MolGPS - Foundational GNN for molecular property prediction
6. Uni-Mol - 3D molecular pre-training

We will:
- Load pre-trained models
- Extract molecular representations
- Train simple property predictors on top
- Compute fragment attributions using integrated gradients
- Analyze decoupling by ECFP2 environment
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, List, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path


# ============================================================================
# Model URLs and Installation Instructions
# ============================================================================

PRETRAINED_MODELS = {
    'GraphMVP': {
        'repo': 'https://github.com/chao1224/GraphMVP',
        'paper': 'https://openreview.net/forum?id=xQUe1pOKPam',
        'install': 'pip install torch-geometric && git clone https://github.com/chao1224/GraphMVP',
        'checkpoint': 'GraphMVP_G/model.pth',
    },
    'MolCLR': {
        'repo': 'https://github.com/yuyangw/MolCLR',
        'paper': 'https://arxiv.org/abs/2102.10056',
        'install': 'pip install torch-geometric && git clone https://github.com/yuyangw/MolCLR',
        'checkpoint': 'ckpt/model.pth',
    },
    'GEM': {
        'repo': 'https://github.com/PaddlePaddle/PaddleHelix',
        'paper': 'https://www.nature.com/articles/s42256-021-00438-4',
        'install': 'pip install paddlepaddle paddlehelix',
        'checkpoint': 'pretrained_models/GEM_model.pdparams',
    },
    'KPGT': {
        'repo': 'https://github.com/lihan97/KPGT',
        'paper': 'https://www.nature.com/articles/s41467-023-43214-1',
        'install': 'git clone https://github.com/lihan97/KPGT',
        'checkpoint': 'ckpt/KPGT.pth',
    },
    'Uni-Mol': {
        'repo': 'https://github.com/dptech-corp/Uni-Mol',
        'paper': 'https://chemrxiv.org/engage/chemrxiv/article-details/6318b529bada388485bc8361',
        'install': 'pip install unimol_tools',
        'checkpoint': 'unimol pretrained weights',
    },
}


def print_installation_guide():
    """Print installation instructions for all models."""
    print("=" * 80)
    print("Pre-trained Model Installation Guide")
    print("=" * 80)

    for model_name, info in PRETRAINED_MODELS.items():
        print(f"\n{model_name}:")
        print(f"  Paper: {info['paper']}")
        print(f"  Repo: {info['repo']}")
        print(f"  Install: {info['install']}")
        print(f"  Checkpoint: {info['checkpoint']}")


# ============================================================================
# Wrapper Classes for Different Pre-trained Models
# ============================================================================

class ModelWrapper:
    """Base wrapper class for pre-trained models."""

    def __init__(self, model_name: str, device='cuda'):
        self.model_name = model_name
        self.device = device
        self.model = None

    def load_model(self, checkpoint_path: str = None):
        """Load pre-trained model."""
        raise NotImplementedError

    def encode(self, smiles_list: List[str]) -> np.ndarray:
        """Encode SMILES to molecular representations."""
        raise NotImplementedError

    def get_atom_contributions(self, smiles: str, property_predictor) -> np.ndarray:
        """Get atom-level contributions using integrated gradients."""
        raise NotImplementedError


class GraphMVPWrapper(ModelWrapper):
    """Wrapper for GraphMVP model."""

    def load_model(self, checkpoint_path: str = None):
        try:
            # Try to import GraphMVP
            import sys
            sys.path.append('./GraphMVP')
            from src.model import GNN

            self.model = GNN(num_layer=5, emb_dim=300, JK='last', drop_ratio=0.5, gnn_type='gin')

            if checkpoint_path and Path(checkpoint_path).exists():
                state_dict = torch.load(checkpoint_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
                print(f"Loaded GraphMVP checkpoint from {checkpoint_path}")
            else:
                print("Warning: No checkpoint loaded, using random initialization")

            self.model = self.model.to(self.device)
            self.model.eval()
            return True

        except Exception as e:
            print(f"Failed to load GraphMVP: {e}")
            print("Please install GraphMVP following the instructions above")
            return False


class MolCLRWrapper(ModelWrapper):
    """Wrapper for MolCLR model."""

    def load_model(self, checkpoint_path: str = None):
        try:
            import sys
            sys.path.append('./MolCLR')
            from models.ginet_finetune import GINet

            self.model = GINet(num_layer=5, emb_dim=300, num_tasks=1, JK='last', drop_ratio=0.5)

            if checkpoint_path and Path(checkpoint_path).exists():
                state_dict = torch.load(checkpoint_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
                print(f"Loaded MolCLR checkpoint from {checkpoint_path}")
            else:
                print("Warning: No checkpoint loaded, using random initialization")

            self.model = self.model.to(self.device)
            self.model.eval()
            return True

        except Exception as e:
            print(f"Failed to load MolCLR: {e}")
            print("Please install MolCLR following the instructions above")
            return False


class UniMolWrapper(ModelWrapper):
    """Wrapper for Uni-Mol model."""

    def load_model(self, checkpoint_path: str = None):
        try:
            from unimol_tools import MolTrain, MolPredict

            self.model = MolPredict(load_model='unimol')
            print("Loaded Uni-Mol model")
            return True

        except Exception as e:
            print(f"Failed to load Uni-Mol: {e}")
            print("Please install: pip install unimol_tools")
            return False


# ============================================================================
# Simple Property Predictor on Top of Pre-trained Representations
# ============================================================================

class PropertyPredictor(nn.Module):
    """Simple MLP for property prediction on top of pre-trained representations."""

    def __init__(self, input_dim: int, hidden_dim: int = 256, dropout: float = 0.2):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x):
        return self.mlp(x)


# ============================================================================
# Fragment Attribution Analysis
# ============================================================================

def compute_fragment_attributions_from_embeddings(
    smiles_list: List[str],
    embeddings: np.ndarray,
    property_values: np.ndarray,
    model_wrapper: ModelWrapper
) -> pd.DataFrame:
    """
    Compute fragment attributions using a simple approach:
    1. Train a property predictor on embeddings
    2. Use gradient-based attribution
    3. Map back to fragments
    """
    # This is a placeholder - actual implementation would require
    # model-specific atom-level attribution methods
    pass


# ============================================================================
# Decoupling Analysis
# ============================================================================

def analyze_decoupling_for_model(
    model_name: str,
    property_name: str,
    data_path: str = './sme_data'
) -> Dict:
    """
    Analyze fragment contribution decoupling for a specific model and property.

    Returns metrics comparing:
    - Original fragment contribution variance
    - Grouped (by ECFP2 env) fragment contribution variance
    - Variance reduction percentage
    - Statistical significance
    """

    print(f"\n{'='*80}")
    print(f"Analyzing {model_name} on {property_name}")
    print(f"{'='*80}")

    # Load existing SME data for comparison
    try:
        df = pd.read_csv(f'{data_path}/sme_opt_detect_{property_name}.csv')
        print(f"Loaded {len(df)} data points")
    except FileNotFoundError:
        print(f"Data file not found: {data_path}/sme_opt_detect_{property_name}.csv")
        return {}

    # TODO: Load model and compute attributions
    # This would require:
    # 1. Loading the pre-trained model
    # 2. Computing molecular representations
    # 3. Training property predictor
    # 4. Computing atom/fragment attributions
    # 5. Grouping by ECFP2 environment
    # 6. Computing variance reduction

    results = {
        'model': model_name,
        'property': property_name,
        'status': 'placeholder',
        'note': 'Requires model-specific implementation'
    }

    return results


# ============================================================================
# Visualization
# ============================================================================

def create_comparison_plot(results_df: pd.DataFrame, save_path: str = None):
    """Create comparison plot across models and properties."""

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Variance reduction by model
    ax = axes[0, 0]
    results_df.groupby('model')['variance_reduction'].mean().plot(kind='bar', ax=ax)
    ax.set_title('Average Variance Reduction by Model')
    ax.set_ylabel('Variance Reduction (%)')
    ax.grid(axis='y', alpha=0.3)

    # 2. Variance reduction by property
    ax = axes[0, 1]
    results_df.groupby('property')['variance_reduction'].mean().plot(kind='bar', ax=ax, color='coral')
    ax.set_title('Average Variance Reduction by Property')
    ax.set_ylabel('Variance Reduction (%)')
    ax.grid(axis='y', alpha=0.3)

    # 3. Heatmap: model x property
    ax = axes[1, 0]
    pivot = results_df.pivot_table(values='variance_reduction', index='model', columns='property')
    sns.heatmap(pivot, annot=True, fmt='.1f', cmap='RdYlGn', center=0, ax=ax)
    ax.set_title('Variance Reduction Heatmap')

    # 4. Distribution of variance reduction
    ax = axes[1, 1]
    for model in results_df['model'].unique():
        model_data = results_df[results_df['model'] == model]['variance_reduction']
        ax.hist(model_data, alpha=0.5, label=model, bins=20)
    ax.set_xlabel('Variance Reduction (%)')
    ax.set_ylabel('Frequency')
    ax.set_title('Distribution of Variance Reduction')
    ax.legend()
    ax.grid(alpha=0.3)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    else:
        plt.savefig('./sme_data/pretrained_models_comparison.png', dpi=300, bbox_inches='tight')

    plt.close()
    print(f"Saved comparison plot")


# ============================================================================
# Main Experiment Pipeline
# ============================================================================

def main():
    """Main experiment pipeline."""

    print("=" * 80)
    print("Fragment Contribution Decoupling Analysis")
    print("Across Multiple Pre-trained Molecular Models")
    print("=" * 80)

    # Print installation guide
    print_installation_guide()

    print("\n" + "=" * 80)
    print("Experiment Design")
    print("=" * 80)
    print("""
This experiment will:

1. Load multiple pre-trained molecular graph models:
   - GraphMVP (2D/3D contrastive learning)
   - MolCLR (molecular contrastive learning)
   - GEM (geometry-enhanced)
   - KPGT (knowledge-guided)
   - Uni-Mol (3D pre-training)

2. For each model and property:
   - Extract molecular representations
   - Train a simple property predictor
   - Compute fragment attributions
   - Group fragments by ECFP2 environment
   - Measure variance reduction

3. Compare results across models to test if decoupling is:
   - Model-agnostic (works across different architectures)
   - Property-specific (varies by molecular property)
   - Statistically significant

Expected outcome: If ECFP2 environment grouping consistently reduces
variance across different models, this suggests the decoupling phenomenon
is a fundamental property of molecular structure, not an artifact of
a specific model architecture.
    """)

    # Properties to test
    properties = ['ESOL', 'hERG', 'lipop', 'BBBP', 'Mutagenicity']

    # Models to test (start with available ones)
    models_to_test = ['GraphMVP', 'MolCLR', 'Uni-Mol']

    print("\n" + "=" * 80)
    print("Next Steps")
    print("=" * 80)
    print("""
To run this experiment, you need to:

1. Install the pre-trained models (see installation guide above)

2. Download model checkpoints:
   - GraphMVP: https://github.com/chao1224/GraphMVP/releases
   - MolCLR: https://github.com/yuyangw/MolCLR/releases
   - Uni-Mol: pip install unimol_tools (auto-downloads)

3. Implement model-specific attribution methods:
   - Integrated gradients for atom-level contributions
   - Map atom contributions to fragments
   - Group by ECFP2 environment

4. Run the full analysis pipeline

Would you like me to:
a) Implement the attribution analysis for a specific model first?
b) Create a simplified version using existing embeddings?
c) Focus on one model (e.g., Uni-Mol which is easiest to install)?
    """)


if __name__ == '__main__':
    main()
