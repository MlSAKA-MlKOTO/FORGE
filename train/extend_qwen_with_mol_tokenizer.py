"""
Extend Qwen model with Qwen3MolTokenizer and initialize new token embeddings.

Usage:
    python extend_qwen_with_mol_tokenizer.py \
        --base_model /path/to/qwen/model \
        --output_dir /path/to/output
"""

import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from qwen3_mol_tokenizer import Qwen3MolTokenizer, SMILES_ATOMS


def extend_model_embeddings(model, tokenizer, base_tokenizer):
    """
    Extend model embedding layers to accommodate new tokens.
    Initialize new <smi>X tokens with embeddings from original X tokens.
    """
    old_vocab_size = len(base_tokenizer)
    new_vocab_size = len(tokenizer)

    if old_vocab_size == new_vocab_size:
        print("No new tokens added, skipping embedding extension.")
        return model

    print(f"Extending embeddings: {old_vocab_size} -> {new_vocab_size} (+{new_vocab_size - old_vocab_size} tokens)")

    # Resize token embeddings
    model.resize_token_embeddings(new_vocab_size)

    # Get embedding layers
    input_embeddings = model.get_input_embeddings().weight.data
    output_embeddings = model.get_output_embeddings().weight.data

    # Initialize new tokens by copying from original tokens
    with torch.no_grad():
        # Handle <start_smiles> and <end_smiles> with mean
        mean_embedding = input_embeddings[:old_vocab_size].mean(dim=0)

        start_smiles_id = tokenizer.convert_tokens_to_ids('<start_smiles>')
        end_smiles_id = tokenizer.convert_tokens_to_ids('<end_smiles>')

        if start_smiles_id >= old_vocab_size:
            input_embeddings[start_smiles_id] = mean_embedding
            output_embeddings[start_smiles_id] = mean_embedding
            print(f"  Initialized <start_smiles> (id={start_smiles_id}) with mean embedding")

        if end_smiles_id >= old_vocab_size:
            input_embeddings[end_smiles_id] = mean_embedding
            output_embeddings[end_smiles_id] = mean_embedding
            print(f"  Initialized <end_smiles> (id={end_smiles_id}) with mean embedding")

        # Initialize <smi>X tokens by copying from original X tokens
        initialized_count = 0
        fallback_count = 0

        for atom in SMILES_ATOMS:
            smi_token = f'<smi>{atom}'
            smi_id = tokenizer.convert_tokens_to_ids(smi_token)

            if smi_id < old_vocab_size:
                continue  # Already in vocab

            # Try to find the original token in base tokenizer
            # For single chars, tokenize directly
            base_tokens = base_tokenizer.tokenize(atom)

            if len(base_tokens) == 1:
                # Single token match - copy its embedding
                base_id = base_tokenizer.convert_tokens_to_ids(base_tokens[0])
                input_embeddings[smi_id] = input_embeddings[base_id].clone()
                output_embeddings[smi_id] = output_embeddings[base_id].clone()
                initialized_count += 1
                print(f"  <smi>{atom} (id={smi_id}) <- {base_tokens[0]} (id={base_id})")
            else:
                # Multi-token or not found - use mean of base tokens
                if len(base_tokens) > 0:
                    base_ids = [base_tokenizer.convert_tokens_to_ids(t) for t in base_tokens]
                    avg_emb = input_embeddings[base_ids].mean(dim=0)
                    input_embeddings[smi_id] = avg_emb
                    output_embeddings[smi_id] = avg_emb
                    print(f"  <smi>{atom} (id={smi_id}) <- mean of {base_tokens}")
                else:
                    # Fallback to global mean
                    input_embeddings[smi_id] = mean_embedding
                    output_embeddings[smi_id] = mean_embedding
                    print(f"  <smi>{atom} (id={smi_id}) <- global mean (fallback)")
                fallback_count += 1

    print(f"\nSummary:")
    print(f"  Direct copy: {initialized_count} tokens")
    print(f"  Fallback (mean): {fallback_count} tokens")

    return model


def main():
    parser = argparse.ArgumentParser(description="Extend Qwen model with molecule tokenizer")
    parser.add_argument("--base_model", type=str, required=True,
                        help="Path to base Qwen model")
    parser.add_argument("--output_dir", type=str, required=True,
                        help="Output directory for extended model")
    args = parser.parse_args()

    print("=" * 80)
    print("Extending Qwen Model with Qwen3MolTokenizer")
    print("=" * 80)

    # Load base tokenizer
    print(f"\n1. Loading base tokenizer from {args.base_model}")
    base_tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    print(f"   Base vocab size: {len(base_tokenizer)}")

    # Create extended tokenizer
    print(f"\n2. Creating Qwen3MolTokenizer")
    mol_tokenizer = Qwen3MolTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    print(f"   Extended vocab size: {len(mol_tokenizer)}")
    print(f"   New tokens added: {len(mol_tokenizer) - len(base_tokenizer)}")

    # Load model
    print(f"\n3. Loading base model from {args.base_model}")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="cpu"  # Load to CPU first to avoid OOM
    )
    print(f"   Model loaded: {model.config.model_type}")

    # Extend embeddings
    print(f"\n4. Extending model embeddings")
    model = extend_model_embeddings(model, mol_tokenizer, base_tokenizer)

    # Save extended model and tokenizer
    print(f"\n5. Saving extended model to {args.output_dir}")
    model.save_pretrained(args.output_dir)
    mol_tokenizer.save_pretrained(args.output_dir)

    print("\n" + "=" * 80)
    print("Done! Extended model saved to:", args.output_dir)
    print("=" * 80)

    # Verification
    print("\nVerification:")
    print(f"  Model vocab size: {model.config.vocab_size}")
    print(f"  Tokenizer vocab size: {len(mol_tokenizer)}")
    print(f"  Input embeddings shape: {model.get_input_embeddings().weight.shape}")
    print(f"  Output embeddings shape: {model.get_output_embeddings().weight.shape}")

    # Test tokenization
    print("\nTest tokenization:")
    test_text = "Molecule: <start_smiles>CCO<end_smiles>"
    tokens = mol_tokenizer.tokenize(test_text)
    print(f"  Text: {test_text}")
    print(f"  Tokens: {tokens}")
    print(f"  Token IDs: {mol_tokenizer.encode(test_text, add_special_tokens=False)}")


if __name__ == "__main__":
    main()
