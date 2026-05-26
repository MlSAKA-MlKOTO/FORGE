# import random
import time

# import os
# from functools import cache


SPECIAL_TAGS = {
    "SMILES": {"start": "[START_SMILES]", "end": "[END_SMILES]"},
    "MODIFY": {"start": "[MODIFY]", "end": "[/MODIFY]"},
    "synonym": {"start": "[SYNONYM]", "end": "[/SYNONYM]"},
    "RELATED": {"start": "[RELATED]", "end": "[/RELATED]"},
    "similarity": {"start": "[SIMILAR]", "end": "[/SIMILAR]", "type": float},
    "PROPERTY": {"start": "[PROPERTY]", "end": "[/PROPERTY]"},
    "SAS": {"start": "[SAS]", "end": "[/SAS]", "type": float},
    "WEIGHT": {"start": "[WEIGHT]", "end": "[/WEIGHT]", "type": float},
    "TPSA": {"start": "[TPSA]", "end": "[/TPSA]", "type": float},
    "CLOGP": {"start": "[CLOGP]", "end": "[/CLOGP]", "type": float},
    "QED": {"start": "[QED]", "end": "[/QED]", "type": float},
    "NUMHDONORS": {"start": "[NUMHDONORS]", "end": "[/NUMHDONORS]"},
    "NUMHACCEPTORS": {"start": "[NUMHACCEPTORS]", "end": "[/NUMHACCEPTORS]"},
    "NUMHETEROATOMS": {"start": "[NUMHETEROATOMS]", "end": "[/NUMHETEROATOMS]"},
    "NUMROTATABLEBONDS": {
        "start": "[NUMROTATABLEBONDS]",
        "end": "[/NUMROTATABLEBONDS]",
    },
    "NOCOUNT": {"start": "[NOCOUNT]", "end": "[/NOCOUNT]"},
    "NHOHCOUNT": {"start": "[NHOHCOUNT]", "end": "[/NHOHCOUNT]"},
    "RINGCOUNT": {"start": "[RINGCOUNT]", "end": "[/RINGCOUNT]"},
    "HEAVYATOMCOUNT": {"start": "[HEAVYATOMCOUNT]", "end": "[/HEAVYATOMCOUNT]"},
    "FRACTIONCSP3": {
        "start": "[FRACTIONCSP3]",
        "end": "[/FRACTIONCSP3]",
        "type": float,
    },
    "NUMAROMATICRINGS": {
        "start": "[NUMAROMATICRINGS]",
        "end": "[/NUMAROMATICRINGS]",
    },
    "NUMSATURATEDRINGS": {
        "start": "[NUMSATURATEDRINGS]",
        "end": "[/NUMSATURATEDRINGS]",
    },
    "NUMAROMATICHETEROCYCLES": {
        "start": "[NUMAROMATICHETEROCYCLES]",
        "end": "[/NUMAROMATICHETEROCYCLES]",
    },
    "NUMAROMATICCARBOCYCLES": {
        "start": "[NUMAROMATICCARBOCYCLES]",
        "end": "[/NUMAROMATICCARBOCYCLES]",
    },
    "NUMSATURATEDHETEROCYCLES": {
        "start": "[NUMSATURATEDHETEROCYCLES]",
        "end": "[/NUMSATURATEDHETEROCYCLES]",
    },
    "NUMSATURATEDCARBOCYCLES": {
        "start": "[NUMSATURATEDCARBOCYCLES]",
        "end": "[/NUMSATURATEDCARBOCYCLES]",
    },
    "NUMALIPHATICRINGS": {
        "start": "[NUMALIPHATICRINGS]",
        "end": "[/NUMALIPHATICRINGS]",
    },
    "NUMALIPHATICHETEROCYCLES": {
        "start": "[NUMALIPHATICHETEROCYCLES]",
        "end": "[/NUMALIPHATICHETEROCYCLES]",
    },
    "NUMALIPHATICCARBOCYCLES": {
        "start": "[NUMALIPHATICCARBOCYCLES]",
        "end": "[/NUMALIPHATICCARBOCYCLES]",
    },
    "IUPAC": {"start": "[IUPAC]", "end": "[/IUPAC]"},
    "VAR_NAME": {"start": "[VAR_NAME]", "end": "[/VAR_NAME]"},
    "VAR_DESC": {"start": "[VAR_DESC]", "end": "[/VAR_DESC]"},
    "VAR_VAL": {"start": "[VAR_VAL]", "end": "[/VAR_VAL]"},
    "ASSAY_NAME": {"start": "[ASSAY_NAME]", "end": "[/ASSAY_NAME]"},
    "ASSAY_DESC": {"start": "[ASSAY_DESC]", "end": "[/ASSAY_DESC]"},
    "formula": {"start": "[FORMULA]", "end": "[/FORMULA]"},
}


def delete_empty_tags(compound_json):
    for k, v in list(compound_json.items()):
        if v == [] or v == "":
            del compound_json[k]
    return compound_json


def generate_formatted_string(compound_json, rng, model_config):
    key_value_pairs = []
    key = "SMILES"
    value = compound_json.get(key, "")
    if rng.integers(2) == 0:
        if value:
            key_value_pairs.append(format_key_value(key, value, rng))
            del compound_json[key]
    keys = list(compound_json.keys())
    rng.shuffle(keys)

    for key in keys:
        key_value_pairs.append(format_key_value(key, compound_json[key], rng))
    compound_formatted_string = (
        "".join(key_value_pairs) + model_config.separator_token
    )  # get_tokenizer().eos_token
    return compound_formatted_string


def generate_formatted_string_v2(compound_json, rng, model_config):
    """
    根据新的规则生成格式化的字符串:
    1. 所有非SMILES/MODIFY的属性（包括SIMILAR）都在SMILES之前，并且它们的顺序是随机的。
    2. 如果存在MODIFY键，它会紧跟在所有其他属性之后，并紧挨着SMILES。
       形成 ...[其他属性]...[MODIFY]...[/MODIFY][START_SMILES]... 的结构。
    3. 如果不存在MODIFY键，SMILES会跟在所有其他随机排序的属性之后。
    """
    # 创建一个数据的副本以避免修改原始输入
    data = compound_json.copy()

    # 1. 提前处理 SMILES 和 MODIFY 块，将它们从主数据中分离出来
    smiles_value = data.pop("SMILES", "")
    smiles_chunk = format_key_value("SMILES", smiles_value, rng)
    
    modify_chunk = None
    if "MODIFY" in data:
        modify_value = data.pop("MODIFY", "")
        modify_chunk = format_key_value("MODIFY", modify_value, rng)

    # 2. 获取所有剩余的“前置属性”键
    # 此时 data 中已经不包含 "SMILES" 和 "MODIFY"
    pre_smiles_keys = list(data.keys())
    
    # 3. 随机打乱这些前置属性的顺序
    rng.shuffle(pre_smiles_keys)

    # 4. 根据打乱的顺序生成前置属性的字符串列表
    pre_smiles_parts = []
    for key in pre_smiles_keys:
        pre_smiles_parts.append(format_key_value(key, data[key], rng))
    
    # 5. 根据规则组装最终的字符串
    final_parts = pre_smiles_parts
    
    if modify_chunk:
        # 如果有 MODIFY，则遵循 MODIFY -> SMILES 的固定顺序
        final_parts.append(modify_chunk)
        final_parts.append(smiles_chunk)
    else:
        # 如果没有 MODIFY，SMILES 就在所有其他属性之后
        final_parts.append(smiles_chunk)

    # 6. 连接所有部分并添加分隔符
    return "".join(final_parts) + model_config.separator_token

def format_key_value(key, value, rng):

    if key == "CID":
        return ""
    formatted_string = ""
    if key == "related":
        if len(value) > 10:
            # value = random.sample(value, 5)
            value = rng.choice(value, size=10, replace=False, shuffle=False)
        for pair in value:
            rounded_sim = "{:.2f}".format(float(pair["similarity"]))
            formatted_string += f"{SPECIAL_TAGS['similarity']['start']}{pair['SMILES']} {rounded_sim}{SPECIAL_TAGS['similarity']['end']}"  # noqa
    elif key == "experimental":
        for pair in value:
            formatted_string += f"[PROPERTY]{pair['PROPERTY_NAME']} {pair['PROPERTY_VALUE']}[/PROPERTY]"  # noqa
    elif key == "synonyms":
        for val in value:
            formatted_string += f"{SPECIAL_TAGS['synonym']['start']}{val['name']}{SPECIAL_TAGS['synonym']['end']}"  # noqa
    else:
        try:
            if SPECIAL_TAGS[key].get("type") is float:
                value = "{:.2f}".format(float(value))
                assert len(value.split(".")[-1]) == 2
            start = SPECIAL_TAGS[key]["start"]
            end = SPECIAL_TAGS[key]["end"]
        except Exception as e:
            print(e)
            print("Failed to parse: ", key, value)
            start = value = end = ""
        return f"{start}{value}{end}"

    return formatted_string



# ======== Qwen ChatML format ========

PROPERTY_NAMES = {
    "QED": "QED",
    "SAS": "SA Score",
    "WEIGHT": "Molecular Weight",
    "CLOGP": "CLogP",
    "TPSA": "TPSA",
}


def format_property_text(key, value):
    """Format a single property as natural language text."""
    if SPECIAL_TAGS.get(key, {}).get("type") is float:
        value = "{:.2f}".format(float(value))
    name = PROPERTY_NAMES.get(key, key)
    return f"{name}: {value}"


def format_similar_molecules_text(related_list, rng, max_items=10):
    """Format related molecules as text lines."""
    if len(related_list) > max_items:
        related_list = rng.choice(
            related_list, size=max_items, replace=False, shuffle=False
        ).tolist()
    lines = []
    for pair in related_list:
        sim = "{:.2f}".format(float(pair["similarity"]))
        lines.append(f'"{pair["SMILES"]}" (similarity: {sim})')
    return "\n".join(lines)


def format_experimental_text(experimental_list):
    """Format experimental properties as text lines."""
    lines = []
    for pair in experimental_list:
        lines.append(f'{pair["PROPERTY_NAME"]}: {pair["PROPERTY_VALUE"]}')
    return "\n".join(lines)


def generate_qwen_data(compound_json, rng):
    """
    Convert a compound_json dict (same input as generate_formatted_string_v2)
    into a dict with {instruction, input, output} for Qwen ChatML training.

    The input field contains molecule properties + similar molecules.
    The output field contains the modification + resulting SMILES.
    """
    data = compound_json.copy()

    smiles_value = data.pop("SMILES", "")
    modify_value = data.pop("MODIFY", None)
    data.pop("CID", None)

    related_list = data.pop("related", None)
    experimental_list = data.pop("experimental", None)

    # Build property lines (randomized order)
    prop_keys = list(data.keys())
    rng.shuffle(prop_keys)
    prop_lines = []
    for key in prop_keys:
        if key in SPECIAL_TAGS:
            prop_lines.append(format_property_text(key, data[key]))

    # Build input text
    parts = []
    if prop_lines:
        parts.append("Properties:\n" + "\n".join(prop_lines))
    if experimental_list:
        parts.append(
            "Experimental:\n" + format_experimental_text(experimental_list)
        )
    if related_list:
        parts.append(
            "Similar molecules:\n"
            + format_similar_molecules_text(related_list, rng)
        )

    input_text = "\n\n".join(parts)

    # Build output text
    output_parts = []
    if modify_value:
        output_parts.append(f"Modification: {modify_value}")
    output_parts.append(f"Result: \"{smiles_value}\"")
    output_text = "\n".join(output_parts)

    return {
        "instruction": "",
        "input": input_text,
        "output": output_text,
    }


if __name__ == "__main__":
    import numpy as np
    from types import SimpleNamespace

    # 1. 准备一个符合格式的输入字典
    molecule_to_format = {
        "SMILES": "CC(=O)OC1=CC=CC=C1C(=O)O",
        "QED": 0.513,
        "SAS": 2.18,
        "WEIGHT": 180.16,
        "CLOGP": 1.31,
        "TPSA": 63.60,
        'MODIFY': '*C to *CCCCC',
        "related": [
            {"SMILES": "O=C(Oc1ccccc1C(=O)O)c1ccccc1O", "similarity": "0.59"},
            {"SMILES": "O=C(Oc1ccccc1C(=O)O)c1ccccc1OC", "similarity": "0.69"},
        ],
        "experimental": [
            {"PROPERTY_NAME": "Vapor Pressure", "PROPERTY_VALUE": "2.52X10-5 mm Hg at 25 °C"}
        ],
        "CID": 2244 # 这个键会被忽略
    }

    # 2. 设置必要的对象
    rng = np.random.default_rng(seed=42)

    # === ChemLactica format ===
    model_config = SimpleNamespace(separator_token="<|endoftext|>")
    formatted_string = generate_formatted_string_v2(molecule_to_format.copy(), rng, model_config)
    print("--- ChemLactica 格式 ---")
    print(formatted_string)

    # === Qwen format ===
    rng2 = np.random.default_rng(seed=42)
    qwen_data = generate_qwen_data(molecule_to_format.copy(), rng2)
    print("\n--- Qwen 格式 ---")
    print(f"instruction: {qwen_data['instruction']!r}")
    print(f"input:\n{qwen_data['input']}")
    print(f"output:\n{qwen_data['output']}")