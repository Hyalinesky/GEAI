import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

def read_jsonl(file_path):
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line_num, line in enumerate(f, 1):
            if line.strip():  # 确保行不为空
                try:
                    # 解析JSON数据
                    json_data = json.loads(line)
                    
                    # 检查数据类型并相应处理
                    if isinstance(json_data, list):
                        # 如果是列表，将列表中的每个项添加到数据中
                        for item in json_data:
                            data.append(item)
                    elif isinstance(json_data, dict):
                        # 如果是字典，直接添加到数据中
                        data.append(json_data)
                        
                except json.JSONDecodeError as e:
                    print(f"Error parsing line {line_num}: {line.strip()}")
                    print(f"Error message: {e}")
    return data
# 加载模型和分词器
model_name = "results/Qwen2.5-1.5B-GRPO-v7/checkpoint-2253"
print(f"Loading model from {model_name}...")
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)
tokenizer = AutoTokenizer.from_pretrained(model_name)
print("Model loaded successfully.")

# 读取数据
print("Reading test data...")
test_data = read_jsonl('eval/test_412.jsonl')
# test_data = read_jsonl('eval/personal_test.jsonl')
print(f"Loaded {len(test_data)} test examples.")

# 创建输出文件
# output_file = 'eval/Qwen2.5-1.5B-GRPO-v6-1000.jsonl'
output_file = 'eval/v4_Qwen2.5-1.5B-GRPO-v10-2253.jsonl'
with open(output_file, 'w', encoding='utf-8') as f:
    # 清空文件
    pass

# 处理每条数据并调用模型，实时写入结果
print("Starting inference...")
for item in tqdm(test_data, desc="Processing"):
    prompt = item["prompt"] + "你需要先生成简短的思考过程再给出答案。"
    reference_response = item["response"]
    
    # 准备模型输入
    messages = [
        {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
        {"role": "user", "content": prompt}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    
    # 生成回答
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=512
    )
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]
    
    # 解码生成的回答
    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    
    # 保存单条结果
    result = {
        "prompt": prompt,
        "response": response,
        "reference_response": reference_response
    }
    
    # 实时写入文件
    with open(output_file, 'a', encoding='utf-8') as f:
        f.write(json.dumps([result], ensure_ascii=False) + '\n')

print(f"处理完成，结果已保存至 {output_file}")