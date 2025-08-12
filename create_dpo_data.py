import json
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from tqdm import tqdm
import re
import random
import argparse
from utils import get_similarity_score

# Load tokenizer and model
def load_model_and_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map="auto"
    )
    
    # Add pad token if not present
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    return model, tokenizer

# Load data from JSON file and format for conversational format
def load_data_from_json(file_path, start_idx=0, end_idx=None):
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    
    # 应用数据范围限制
    if end_idx is None:
        data = data[start_idx:]
    else:
        data = data[start_idx:end_idx]
    
    formatted_data = []
    for item in data:
        # Format as conversational messages
        messages = [
            {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
            {"role": "user", "content": item["instruction"] + "你需要先生成详细的思考过程再给出答案。"}
        ]
        
        formatted_data.append({
            "prompt": messages,  # This will make is_conversational return True
            "answer": item["output"],  # Keep this for reward function compatibility
            "instruction": item["instruction"]  # Keep original instruction for output
        })
    
    return formatted_data

# Generate response using the model
def generate_response(model, tokenizer, prompt_messages, max_length=2048, temperature=0.7, do_sample=True):
    # Convert messages to text format
    prompt_text = ""
    for msg in prompt_messages:
        if msg["role"] == "system":
            prompt_text += f"<|im_start|>system\n{msg['content']}<|im_end|>\n"
        elif msg["role"] == "user":
            prompt_text += f"<|im_start|>user\n{msg['content']}<|im_end|>\n"
    prompt_text += "<|im_start|>assistant\n"
    
    # Tokenize
    inputs = tokenizer(prompt_text, return_tensors="pt").to(model.device)
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            max_length=max_length,
            temperature=temperature,
            do_sample=do_sample,
            pad_token_id=tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            attention_mask=inputs.attention_mask
        )
    
    # Decode response (remove prompt)
    response = tokenizer.decode(outputs[0][inputs.input_ids.shape[1]:], skip_special_tokens=True)
    return response.strip()

# Helper function to extract instruction from conversational format
def extract_instruction_from_prompt(prompt):
    """Extract the instruction content from conversational format prompt"""
    if isinstance(prompt, list) and len(prompt) > 0:
        # Find the user message
        for message in prompt:
            if isinstance(message, dict) and message.get("role") == "user":
                return message.get("content", "")
    elif isinstance(prompt, str):
        return prompt
    return ""

# Helper function to decode completions if they are token IDs or message format
def decode_completion(completion):
    """Decode completion to string, handling various formats"""
    if isinstance(completion, str):
        return completion
    elif isinstance(completion, list):
        # Check if it's a list of messages (like [{'role': 'assistant', 'content': '...'}])
        if len(completion) > 0 and isinstance(completion[0], dict):
            # Extract content from the first message
            first_message = completion[0]
            if "content" in first_message:
                return first_message["content"]
            else:
                # Fallback: convert to string
                return str(completion)
        else:
            # If it's a list of token IDs
            try:
                return tokenizer.decode(completion, skip_special_tokens=True)
            except:
                return str(completion)
    elif isinstance(completion, torch.Tensor):
        # If it's a tensor of token IDs
        try:
            return tokenizer.decode(completion.tolist(), skip_special_tokens=True)
        except:
            return str(completion)
    else:
        # Fallback to string conversion
        return str(completion)

# Format reward function
def format_reward_func(prompts, completions, **kwargs):
    rewards = []
    
    for i, completion in enumerate(completions):
        # Decode completion to string if necessary
        completion_str = decode_completion(completion)
        
        # Pattern 1: Direct JSON format
        json_pattern = r'^\s*\{\"source\": \"(.*?)\", \"personlize\": (true|false), \"intent\": \"(.*?)\"\}\s*$'
        json_match = re.search(json_pattern, completion_str, re.DOTALL)
        
        # Pattern 2: Think tag followed by JSON (no space between </think> and {)
        think_pattern = r'^\s*<think>(.*?)</think>\{\"source\": \"(.*?)\", \"personlize\": (true|false), \"intent\": \"(.*?)\"\}\s*$'
        think_match = re.search(think_pattern, completion_str, re.DOTALL)
        
        # Pattern 3: Check if inside <think> tags also contains JSON format
        think_content_pattern = r'^\s*<think>(.*?)</think>'
        think_content_match = re.search(think_content_pattern, completion_str, re.DOTALL)
        
        # Flag to track if JSON format was found inside <think> tags
        json_in_think = False
        
        # Check if there's content inside <think> tags and if it contains JSON format
        if think_content_match:
            think_content = think_content_match.group(1)
            inner_json_match = re.search(r'\{\"source\": \"(.*?)\", \"personlize\": (true|false), \"intent\": \"(.*?)\"\}', think_content)
            if inner_json_match:
                json_in_think = True
        
        if json_match and not json_in_think:
            # Extract components from direct JSON format
            source_value = json_match.group(1)
            personlize_value = json_match.group(2)
            intent_value = json_match.group(3)
        elif think_match and not json_in_think:
            # Extract components from think + JSON format
            source_value = think_match.group(2)
            personlize_value = think_match.group(3)
            intent_value = think_match.group(4)
        else:
            # No valid format found or JSON found inside think tags
            rewards.append(-1.0)
            continue
            
        # Additional rule checks
        if personlize_value == "false" and intent_value != "拒绝改写":
            rewards.append(-1.0)
        elif personlize_value == "true" and intent_value == "拒绝改写":
            rewards.append(-1.0)
        else:
            rewards.append(1.0)
            
    return rewards

# Extract first sentence function
def extract_first_sentence(text):
    """
    从文本中提取第一个句子
    
    Args:
        text (str): 输入文本
    
    Returns:
        str: 第一个句子
    """
    if not text:
        return ""
    
    # 移除前后空白字符
    text = text.strip()
    
    # 按空格分割，取第一个部分作为第一个句子
    parts = text.split()
    if parts:
        return parts[0]
    
    return text

# Score reward function
def score_reward_func(prompts, completions, train_dataset, **kwargs):
    rewards = []
    
    for i, completion in enumerate(completions):
        # 首先进行格式检查
        format_rewards = format_reward_func(prompts[i:i+1], completions[i:i+1], **kwargs)
        if format_rewards[0] == -1.0:
            rewards.append(-1.0)
            continue
        
        # Decode completion to string if necessary
        completion_str = decode_completion(completion)
        
        # Extract instruction from conversational format prompt
        current_prompt = extract_instruction_from_prompt(prompts[i]) if i < len(prompts) else None
        
        # Find matching answer in train_dataset
        answer = None
        if current_prompt:
            for data_item in train_dataset:
                dataset_instruction = extract_instruction_from_prompt(data_item['prompt'])
                if dataset_instruction == current_prompt:
                    answer = data_item['answer']
                    break
        
        if not answer:
            rewards.append(-1.0)
            continue
        
        # Check completion format and extract response_q and response_personlize
        # Pattern 1: Direct JSON format
        json_pattern = r'^\s*\{\"source\": \"(.*?)\", \"personlize\": (true|false), \"intent\": \"(.*?)\"\}\s*$'
        json_match = re.search(json_pattern, completion_str, re.DOTALL)
        
        # Pattern 2: Think tag followed by JSON
        think_pattern = r'^\s*<think>(.*?)</think>\{\"source\": \"(.*?)\", \"personlize\": (true|false), \"intent\": \"(.*?)\"\}\s*$'
        think_match = re.search(think_pattern, completion_str, re.DOTALL)
        
        if json_match:
            response_q = json_match.group(3)
            response_personlize = json_match.group(2)
        elif think_match:
            response_q = think_match.group(4)
            response_personlize = think_match.group(3)
        else:
            rewards.append(-1.0)
            continue
        
        # Extract label_q and label_personlize from answer
        answer_pattern = r'<think>(.*?)</think>\s*\{\"source\": \"(.*?)\", \"personlize\": (true|false), \"intent\": \"(.*?)\"\}'
        answer_match = re.search(answer_pattern, answer, re.DOTALL)
        if not answer_match:
            rewards.append(-1.0)
            continue
        
        label_q = answer_match.group(4)
        label_personlize = answer_match.group(3)
        
        # 提取第一个句子
        response_q_first = extract_first_sentence(response_q)
        label_q_first = extract_first_sentence(label_q)

        if response_q_first == label_q_first:
            # personlize相同且intent相同
            rewards.append(1.0)
        elif label_q_first != "拒绝改写" and response_q_first == "拒绝改写":
            # label_q不等于"拒绝改写"，而response_q等于"拒绝改写"，赋分为0
            rewards.append(0.0)
        else:
            # personlize相同但intent不同，使用相似度计算
            # 创建修改后的completion_str，将intent部分替换为response_q_first
            def replace_intent(match):
                return match.group(1) + response_q_first.replace('"', '\\"') + match.group(3)
            
            if json_match:
                # 对于直接JSON格式，替换intent部分
                modified_completion_str = re.sub(
                    r'(\"intent\": \")(.*?)(\")', 
                    replace_intent,
                    completion_str
                )
            elif think_match:
                # 对于think tag格式，替换intent部分
                modified_completion_str = re.sub(
                    r'(\"intent\": \")(.*?)(\")', 
                    replace_intent,
                    completion_str
                )
            else:
                modified_completion_str = completion_str
            
            similarity_score = get_similarity_score(prompts[i], modified_completion_str, label_q_first)
            rewards.append(float(similarity_score))
    
    return rewards

# Function to remove think tags from response
def remove_think_tags(response):
    """Remove <think></think> tags and their content from response"""
    pattern = r'<think>.*?</think>'
    return re.sub(pattern, '', response, flags=re.DOTALL).strip()

# Main processing function
def process_data_for_dpo(start_idx=0, end_idx=None, model_name="../../models/Mymodels/personal_1.5B_9w/checkpoints", 
                        file_path="data/train_llama_v3.json", output_file="data/dpo.jsonl"):
    # Load model and tokenizer
    print("Loading model and tokenizer...")
    model, tokenizer = load_model_and_tokenizer(model_name)
    
    # Load dataset with range parameters
    print(f"Loading dataset (indices {start_idx} to {end_idx if end_idx else 'end'})...")
    dataset = load_data_from_json(file_path, start_idx, end_idx)
    print(f"Loaded {len(dataset)} data items")
    
    # Statistics
    processed_count = 0
    skipped_count = 0
    all_negative_count = 0
    
    # Open output file for writing
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in tqdm(dataset, desc="Processing prompts"):
            prompt = item["prompt"]
            instruction = item["instruction"]
            original_answer = item["answer"]  # 获取原始答案
            
            responses_with_scores = []
            max_attempts = 8
            
            # Generate responses until we have at least one score=1 and one score=-1
            for attempt in range(max_attempts):
                # Generate response
                response = generate_response(
                    model, tokenizer, prompt, 
                    temperature=0.7 + attempt * 0.1,  # Increase temperature for diversity
                    do_sample=True
                )
                
                # Calculate score
                scores = score_reward_func([prompt], [response], dataset)
                score = scores[0]
                
                responses_with_scores.append((response, score))
                
                # Check if we have sufficient data
                score_1_responses = [r for r, s in responses_with_scores if s == 1.0]
                score_minus1_responses = [r for r, s in responses_with_scores if s == -1.0]
                
                if len(score_1_responses) > 0 and len(score_minus1_responses) > 0:
                    break
            
            # Process results
            score_1_responses = [r for r, s in responses_with_scores if s == 1.0]
            score_minus1_responses = [r for r, s in responses_with_scores if s == -1.0]
            score_0_responses = [r for r, s in responses_with_scores if s == 0.0]
            score_other_responses = [r for r, s in responses_with_scores if s not in [1.0, -1.0, 0.0]]
            all_responses = [r for r, s in responses_with_scores]
            
            # Determine chosen and rejected responses
            chosen_response = None
            rejected_response = None
            
            # 检查是否所有响应都是-1分
            if len(responses_with_scores) > 0 and all(s == -1.0 for r, s in responses_with_scores):
                # 所有响应都是-1分的情况
                chosen_response = original_answer  # 使用原始数据作为chosen
                rejected_response = random.choice(all_responses)  # 随机选择一个生成的响应作为rejected
                all_negative_count += 1
                print(f"All responses scored -1, using original answer as chosen")
            
            # Priority 1: Use score=1 as chosen
            elif len(score_1_responses) > 0:
                chosen_response = random.choice(score_1_responses)
                
                # For rejected, prefer score=-1, then score=0, then other scores
                if len(score_minus1_responses) > 0:
                    rejected_response = random.choice(score_minus1_responses)
                elif len(score_0_responses) > 0:
                    rejected_response = random.choice(score_0_responses)
                elif len(score_other_responses) > 0:
                    rejected_response = random.choice(score_other_responses)
                else:
                    # Last resort: remove think tags from chosen response
                    rejected_response = remove_think_tags(chosen_response)
            
            # Priority 2: If no score=1, use highest score as chosen
            elif len(score_0_responses) > 0 or len(score_other_responses) > 0:
                # Get all non -1 responses
                non_minus1_responses = [(r, s) for r, s in responses_with_scores if s != -1.0]
                if non_minus1_responses:
                    # Sort by score descending and pick the highest
                    non_minus1_responses.sort(key=lambda x: x[1], reverse=True)
                    chosen_response = non_minus1_responses[0][0]
                    
                    # For rejected, prefer score=-1
                    if len(score_minus1_responses) > 0:
                        rejected_response = random.choice(score_minus1_responses)
                    else:
                        # Use the lowest score as rejected
                        rejected_response = non_minus1_responses[-1][0]
            
            # If we still don't have valid pairs, skip this item
            if chosen_response is None or rejected_response is None:
                print(f"Skipping prompt - could not generate valid chosen/rejected pair")
                skipped_count += 1
                continue
            
            # Make sure chosen and rejected are different
            if chosen_response == rejected_response:
                rejected_response = remove_think_tags(chosen_response)
            
            # Create DPO format entry
            dpo_entry = {
                "user": instruction + "你需要先生成详细的思考过程再给出答案。",
                "chosen": chosen_response,
                "rejected": rejected_response
            }
            
            # Write to file immediately
            f.write(json.dumps(dpo_entry, ensure_ascii=False) + '\n')
            f.flush()  # Ensure data is written immediately
            processed_count += 1
    
    print(f"Processing complete. Results saved to {output_file}")
    print(f"Processed: {processed_count}, Skipped: {skipped_count}")
    print(f"Used original answer for all-negative cases: {all_negative_count}")

# Run the processing
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Process data for DPO with configurable range")
    parser.add_argument("--start_idx", type=int, default=0, help="Starting index for data processing")
    parser.add_argument("--end_idx", type=int, default=4500, help="Ending index for data processing (exclusive)")
    parser.add_argument("--model_name", type=str, default="../../models/Mymodels/personal_1.5B_9w/checkpoints", help="Model name or path")
    parser.add_argument("--file_path", type=str, default="data/train_llama_v3.json", help="Input data file path")
    parser.add_argument("--output_file", type=str, default="data/dpo.jsonl", help="Output file path")
    
    args = parser.parse_args()
    
    process_data_for_dpo(
        start_idx=args.start_idx,
        end_idx=args.end_idx,
        model_name=args.model_name,
        file_path=args.file_path,
        output_file=args.output_file
    )
"""
我希望你写一段代码，处理数据

然后，load这个模型model_name = "../../models/Mymodels/personal_1.5B_9w/checkpoints"并生成response。获得response后，调用score_reward_func来打分。每一个prompt要执行多次，直到获得了1条得分为1，一条得分为-1的数据。如果重复了8次生成都没有采样到充足的结果，若所有response得分都为-1则跳过当前prrompt，若所有response得分都为1，则构造一条错误的response为，将任意一条得分为1的response中<think></think>之间的内容都删除，剩余的response作为-1的response。结果需要被写入data/dpo.jsonl中，其中包括prompt，1条得分为1的response，1条得分为-1的response。jsonl中每条数据被构造为{"user": "{item["instruction"] + "你需要先生成详细的思考过程再给出答案。"}", "chosen": "{得分为1的response}", "rejected": "{得分为-1的response}"}你需要添加进度条，并且处理完一条写入一条，不要最后一次性写入

"""