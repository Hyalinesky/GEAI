from datasets import Dataset
from trl import GRPOTrainer, GRPOConfig
from transformers import AutoTokenizer
import re
import json
import torch
from utils import get_similarity_score, get_similarity_score2
 
# Load tokenizer
model_name = "../models/Mymodels/personal_1.5B_9w/checkpoints"
tokenizer = AutoTokenizer.from_pretrained(model_name)

# Load data from JSON file and format for conversational format
def load_data_from_json(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    
    formatted_data = []
    for item in data:
        # Format as conversational messages
        messages = [
            {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
            {"role": "user", "content": item["instruction"] + ""}
        ]
        
        formatted_data.append({
            "prompt": messages,  # This will make is_conversational return True
            "answer": item["output"]  # Keep this for reward function compatibility
        })
    
    return formatted_data

# Load the dataset from the JSON file
file_path = "data/train_llama_v3.json"
data_list = load_data_from_json(file_path)

# Create a Hugging Face dataset
dataset = Dataset.from_list(data_list)

# Now you can use the dataset with GRPOTrainer
# Example of accessing the first element
if len(dataset) > 0:
    print(f"Dataset contains {len(dataset)} examples")
    print(f"First prompt: {dataset[0]['prompt']}")
    print(f"First answer: {dataset[0]['answer']}")

# Global flag to control printing during training vs testing
TRAINING_MODE = False

def set_training_mode(is_training=True):
    global TRAINING_MODE
    TRAINING_MODE = is_training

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

# Format reward function - checks if the completion follows the required format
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

# Score reward function - compares completion with correct answer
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

def score_reward_func(prompts, completions, **kwargs):
    train_dataset = kwargs.get('train_dataset', dataset)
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
        answer_pattern = r'\{\"source\": \"(.*?)\", \"personlize\": (true|false), \"intent\": \"(.*?)\"\}'
        answer_match = re.search(answer_pattern, answer, re.DOTALL)
        if not answer_match:
            rewards.append(-1.0)
            continue

        label_q = answer_match.group(3)  # intent字段
        label_personlize = answer_match.group(2)  # personlize字段
        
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
            
            similarity_score = get_similarity_score2(response_q_first, label_q_first)
            # similarity_score = get_similarity_score(prompts[i], modified_completion_str, label_q_first)
            rewards.append(float(similarity_score))
    
    return rewards

# Length reward function - rewards completions with appropriate token counts
def length_reward_func(prompts, completions, **kwargs):
    rewards = []
    max_think_tokens = 10
    
    for i, completion in enumerate(completions):
        # 首先进行格式检查
        format_rewards = format_reward_func(prompts[i:i+1], completions[i:i+1], **kwargs)
        if format_rewards[0] == -1.0:
            rewards.append(-1.0)
            continue
        
        # Decode completion to string if necessary
        completion_str = decode_completion(completion)
        
        # Pattern 1: Direct JSON format
        json_pattern = r'^\s*\{\"source\": \"(.*?)\", \"personlize\": (true|false), \"intent\": \"(.*?)\"\}\s*$'
        json_match = re.search(json_pattern, completion_str, re.DOTALL)
        
        # Pattern 2: Think tag followed by JSON
        think_pattern = r'^\s*<think>(.*?)</think>\{\"source\": \"(.*?)\", \"personlize\": (true|false), \"intent\": \"(.*?)\"\}\s*$'
        think_match = re.search(think_pattern, completion_str, re.DOTALL)
        
        if json_match:
            # Direct JSON format - no think content
            think_content = ""
        elif think_match:
            # Think + JSON format
            think_content = think_match.group(1)
        else:
            # No valid format found (though this should be caught by format check above)
            rewards.append(-1.0)
            continue
            
        # Tokenize and count tokens
        think_tokens = tokenizer.encode(think_content, add_special_tokens=False)
        think_token_count = len(think_tokens)
        
        # Simple binary reward: 1.0 if think tokens < 10, otherwise -1.0
        if think_token_count < max_think_tokens:
            rewards.append(1.0)
        else:
            rewards.append(-1.0)
            
    return rewards
# def length_reward_func(prompts, completions, **kwargs):
#     rewards = []
#     max_think_tokens = 10
#     min_think_tokens = 5
    
#     for i, completion in enumerate(completions):
#         # Decode completion to string if necessary
#         completion_str = decode_completion(completion)
        
#         # Pattern 1: Direct JSON format
#         json_pattern = r'^\s*\{\"source\": \"(.*?)\", \"personlize\": (true|false), \"intent\": \"(.*?)\"\}\s*$'
#         json_match = re.search(json_pattern, completion_str, re.DOTALL)
        
#         # Pattern 2: Think tag followed by JSON
#         think_pattern = r'^\s*<think>(.*?)</think>\{\"source\": \"(.*?)\", \"personlize\": (true|false), \"intent\": \"(.*?)\"\}\s*$'
#         think_match = re.search(think_pattern, completion_str, re.DOTALL)
        
#         if json_match:
#             # Direct JSON format - no think content
#             think_content = ""
#         elif think_match:
#             # Think + JSON format
#             think_content = think_match.group(1)
#         else:
#             # No valid format found
#             rewards.append(-1.0)
#             continue
            
#         # Tokenize and count tokens
#         think_tokens = tokenizer.encode(think_content, add_special_tokens=False)
#         think_token_count = len(think_tokens)
        
#         # Check if token count exceeds maximum limit
#         if think_token_count > max_think_tokens:
#             rewards.append(-1.0)
#             continue
        
#         # Check if token count is below minimum limit
#         if think_token_count <= min_think_tokens:
#             rewards.append(1.0)
#             continue
        
#         # Calculate linear reward for cases in between
#         # Calculate penalty for think tokens (if above minimum)
#         think_penalty = (think_token_count - min_think_tokens) / (max_think_tokens - min_think_tokens)
        
#         # Linear interpolation between 1.0 and -1.0 based on penalty
#         reward = 1.0 - 2.0 * think_penalty
        
#         rewards.append(reward)
            
#     return rewards

# Combined reward function for training that prints minimal info
def combined_reward_func(prompts, completions, **kwargs):
    train_dataset = kwargs.get('train_dataset', dataset)
    
    # Get individual rewards
    format_rewards = format_reward_func(prompts, completions, **kwargs)
    score_rewards = score_reward_func(prompts, completions, **kwargs)
    length_rewards = length_reward_func(prompts, completions, **kwargs)
    
    # Print key information during training
    if TRAINING_MODE:
        for i in range(len(completions)):
            # Decode completion to string if necessary
            completion_str = decode_completion(completions[i])
            
            # Extract instruction from conversational format prompt
            current_prompt = extract_instruction_from_prompt(prompts[i]) if i < len(prompts) else "N/A"
            
            # Find matching answer in train_dataset
            answer = "N/A"
            for j, data_item in enumerate(train_dataset):
                dataset_instruction = extract_instruction_from_prompt(data_item['prompt'])
                if dataset_instruction == current_prompt:
                    answer = data_item['answer']
                    break
            
            format_reward = format_rewards[i] if i < len(format_rewards) else -1.0
            score_reward = score_rewards[i] if i < len(score_rewards) else -1.0
            length_reward = length_rewards[i] if i < len(length_rewards) else -1.0
            
            print(f"\n--- Rollout {i+1} ---")
            print(f"Raw completion: {completions[i]}")  # Show raw format
            print(f"Decoded response: {completion_str}")
            print(f"Answer: {answer}")
            print(f"Rewards: [{format_reward}, {score_reward}, {length_reward}]")
    
    # Return the average of all three rewards
    combined_rewards = []
    for i in range(len(completions)):
        format_r = format_rewards[i] if i < len(format_rewards) else -1.0
        score_r = score_rewards[i] if i < len(score_rewards) else -1.0
        length_r = length_rewards[i] if i < len(length_rewards) else -1.0
        combined_rewards.append((format_r + score_r + length_r) / 3.0)
    
    return combined_rewards

# Test the reward functions with the provided examples
def test_reward_functions():
    print("\n" + "="*60)
    print("TESTING REWARD FUNCTIONS WITH PROVIDED EXAMPLES")
    print("="*60)
    
    # Test examples in conversational format
    test_prompts = [
        [{"role": "user", "content": "test1"}],
        [{"role": "user", "content": "test2"}]
    ]
    
    # Test with the actual format you're seeing
    test_completions = [
        [{'role': 'assistant', 'content': '{"source": "用户长期行为", "personlize": true, "intent": "解放北路与大连道交口的地理位置和历史沿革"}'}],
        [{'role': 'assistant', 'content': '<think>无。</think>{"source": "用户前序搜索", "personlize": true, "intent": "穿破石的功效和作用"}'}]
    ]
    
    test_answers = [
        '<think>历史关联查询，需个性化。</think>{"source": "前序搜索历史、用户画像兴趣", "personlize": true, "intent": "穿破石的功效与作用"}',
        '<think>历史关联查询，需个性化。</think>{"source": "前序搜索历史、用户画像兴趣", "personlize": true, "intent": "穿破石的功效与作用"}'
    ]
    
    # Create a test dataset in conversational format
    test_dataset = Dataset.from_list([
        {"prompt": [{"role": "user", "content": "test1"}], "answer": test_answers[0]},
        {"prompt": [{"role": "user", "content": "test2"}], "answer": test_answers[1]}
    ])
    
    # Test individual reward functions
    format_rewards = format_reward_func(test_prompts, test_completions)
    score_rewards = score_reward_func(test_prompts, test_completions, train_dataset=test_dataset)
    length_rewards = length_reward_func(test_prompts, test_completions)
    
    print("\n" + "="*60)
    print("SUMMARY OF TEST RESULTS")
    print("="*60)
    for i in range(len(test_completions)):
        print(f"\nExample {i+1}:")
        print(f"Raw completion: {test_completions[i]}")
        print(f"Decoded: {decode_completion(test_completions[i])}")
        print(f"Format reward: {format_rewards[i]}")
        print(f"Score reward: {score_rewards[i]}")
        print(f"Length reward: {length_rewards[i]}")

# Run the test
test_reward_functions()

# Set training mode before training
set_training_mode(True)

training_args = GRPOConfig(
        output_dir="results/Qwen2.5-1.5B-GRPO-v7",
        per_device_train_batch_size=8,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=10,
        num_train_epochs=1.0,
        beta=0.01, # KL散度
        num_generations=8,
        save_steps=500,
        temperature=1.0,
        top_p=1.0,
    )

# Use the combined reward function for training
trainer = GRPOTrainer(
    model=model_name,
    reward_funcs=[combined_reward_func],
    args=training_args,
    train_dataset=dataset,
)

trainer.train()