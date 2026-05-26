from transformers import Qwen2Tokenizer
import re


# All SMILES tokens that need dedicated vocab entries
SMILES_ATOMS = [
    # Organic subset (single letter)
    'B', 'C', 'N', 'O', 'S', 'P', 'F', 'I', 'H',
    # Aromatic
    'b', 'c', 'n', 'o', 's', 'p',
    # Two-letter
    'Br', 'Cl',
    # Brackets (for bracket atoms like [NH3+])
    '[', ']',
    # Bonds and syntax
    '(', ')', '.', '=', '#', '-', '+', '\\', '/', ':', '~', '@', '@@',
    '?', '>', '*', '$',
    # Digits for rings
    '0', '1', '2', '3', '4', '5', '6', '7', '8', '9'
]


class Qwen3MolTokenizer(Qwen2Tokenizer):
    """
    Qwen3 tokenizer with atom-level SMILES tokenization.
    Inherits from Qwen2Tokenizer and adds special handling for molecules.

    Molecule regions marked with <start_smiles>...<end_smiles> are tokenized
    at the atom level. All other text uses standard Qwen2 BPE tokenization.
    """

    # Regex: match two-letter atoms first, then single-letter, then syntax
    # No longer captures [...] as a whole — [ and ] are individual tokens
    SMI_PATTERN = re.compile(
        r"(Br|Cl|@@|"
        # r"\%[0-9]{2}|"
        r"[BCNOSPFIHbcnosp\[\]\(\)\.=\#\-\+\\\/\:\~\@\?\>\*\$]|"
        r"[0-9])"
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        special_tokens = {
            'additional_special_tokens': [
                '<start_smiles>',
                '<end_smiles>',
            ] + [f'<smi>{t}' for t in SMILES_ATOMS]
        }
        self.add_special_tokens(special_tokens)

        # Build mapping: raw SMILES char <-> special token string
        self._smi_to_token = {t: f'<smi>{t}' for t in SMILES_ATOMS}
        self._token_to_smi = {f'<smi>{t}': t for t in SMILES_ATOMS}

    def _tokenize_mol(self, smiles):
        """
        Tokenize SMILES at atom level.
        [NH3+] → <smi>[, <smi>N, <smi>H, <smi>3, <smi>+, <smi>]
        CC(=O)O → <smi>C, <smi>C, <smi>(, <smi>=, <smi>O, <smi>), <smi>O
        """
        raw_tokens = self.SMI_PATTERN.findall(smiles)
        return [self._smi_to_token[t] for t in raw_tokens]

    def tokenize(self, text, **kwargs):
        """
        Override tokenization: atom-level inside <start_smiles>...<end_smiles>,
        standard BPE elsewhere.
        """
        mol_pattern = r'<start_smiles>(.*?)<end_smiles>'

        segments = []
        last_end = 0
        text=text.replace('<smi>','')
        for match in re.finditer(mol_pattern, text):
            if match.start() > last_end:
                pre_text = text[last_end:match.start()]
                if pre_text:
                    segments.append(('text', pre_text))

            smiles = match.group(1).strip()
            segments.append(('mol', smiles))
            last_end = match.end()

        if last_end < len(text):
            post_text = text[last_end:]
            if post_text:
                segments.append(('text', post_text))

        if not segments:
            return super().tokenize(text, **kwargs)

        all_tokens = []
        for seg_type, seg_content in segments:
            if seg_type == 'mol':
                all_tokens.append('<start_smiles>')
                all_tokens.extend(self._tokenize_mol(seg_content))
                all_tokens.append('<end_smiles>')
            else:
                all_tokens.extend(super().tokenize(seg_content, **kwargs))

        return all_tokens

    def convert_tokens_to_string(self, tokens):
        """Convert tokens back to string, restoring SMILES from smi tokens."""
        # Split tokens into segments: text chunks vs molecule chunks
        segments = []
        current_text_tokens = []
        in_molecule = False
        mol_chars = []

        for token in tokens:
            if token == '<start_smiles>':
                if current_text_tokens:
                    segments.append(('text', current_text_tokens))
                    current_text_tokens = []
                in_molecule = True
                mol_chars = []
            elif token == '<end_smiles>':
                in_molecule = False
                smiles = ''.join(mol_chars)
                segments.append(('mol', f'<start_smiles>{smiles}<end_smiles>'))
                mol_chars = []
            elif in_molecule:
                mol_chars.append(token)
            else:
                current_text_tokens.append(token)

        if current_text_tokens:
            segments.append(('text', current_text_tokens))

        parts = []
        for seg_type, seg_content in segments:
            if seg_type == 'text':
                parts.append(super().convert_tokens_to_string(seg_content))
            else:
                parts.append(seg_content)

        result = ''.join(parts)
        result = result.replace('<smi>', '')
        return result
