import json

def clean_output_data(input_file, output_file):
    """
    读取JSON文件，删除output字段中<think>和</think>之间的内容
    """
    # 读取原始数据
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    # 处理每条记录
    for item in data:
        if 'output' in item:
            output_text = item['output']
            
            # 查找<think>和</think>标签
            think_start = output_text.find('<think>')
            think_end = output_text.find('</think>')
            
            if think_start != -1 and think_end != -1:
                # 删除<think>到</think>之间的所有内容
                cleaned_output = output_text[:think_start] + output_text[think_end + 8:]
                item['output'] = cleaned_output
    
    # 保存清理后的数据
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    print(f"处理完成，已保存到 {output_file}")

# 使用示例
clean_output_data('train_llama_v3.json', 'train_llama_v3_cleaned.json')