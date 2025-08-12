import json

def process_jsonl_file(input_file, output_file):
    """
    读取jsonl文件，将每行数据用[]包围，使其变为列表格式
    """
    with open(input_file, 'r', encoding='utf-8') as infile, \
         open(output_file, 'w', encoding='utf-8') as outfile:
        
        for line in infile:
            # 去除行尾的换行符
            line = line.strip()
            if line:  # 确保不是空行
                # 在每行前后添加方括号
                modified_line = '[' + line + ']'
                outfile.write(modified_line + '\n')

# 使用示例
if __name__ == "__main__":
    input_filename = "test_v3.jsonl"
    output_filename = "test_v3_modified.jsonl"
    
    try:
        process_jsonl_file(input_filename, output_filename)
        print(f"文件处理完成！结果已保存到 {output_filename}")
    except FileNotFoundError:
        print(f"错误：找不到文件 {input_filename}")
    except Exception as e:
        print(f"处理文件时发生错误：{e}")