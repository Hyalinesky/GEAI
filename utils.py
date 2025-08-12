import json
import re
from openai import OpenAI

# 设置API信息
API_KEY = "sk---search-query-intent-analysis-llm---jspXGhQLiFB3gTicPli2h/iEGFwveA3EJ7E2MG1BduQzpxrV9riLaIhX+0fBDiKM"
BASE_URL = "http://llms-se.baidu-int.com:8200"

def get_similarity_score(prompt, response, answer):
    """
    计算模型回答与正确答案的一致性分数
    
    Args:
        prompt (list or str): 问题，可能是字典列表格式或字符串格式
        response (str): 模型的回答
        answer (str): 正确答案
    
    Returns:
        int: 一致性分数，1表示一致且正确，-1表示不一致或不正确
    """
    
    def extract_prompt_content(prompt):
        """
        从prompt中提取实际的问题内容
        """
        if isinstance(prompt, list):
            # 如果是列表格式，提取第二个字典中的content
            if len(prompt) >= 2 and isinstance(prompt[1], dict) and 'content' in prompt[1]:
                return prompt[1]['content']
            else:
                # 如果格式不符合预期，尝试找到role为user的content
                for item in prompt:
                    if isinstance(item, dict) and item.get('role') == 'user' and 'content' in item:
                        return item['content']
        elif isinstance(prompt, str):
            # 如果已经是字符串，直接返回
            return prompt
        
        # 如果无法提取，返回空字符串
        return ""
    
    def get_res(prompt):
        client = OpenAI(
            api_key=API_KEY,
            base_url=BASE_URL,
        )
        answer_content = ""
        
        # 创建聊天完成请求，设置温度和top_p以获得最确定的答案
        stream = client.chat.completions.create(
            model="deepseek-chat-0324",
            messages=[
                {"role": "user", "content": prompt}
            ],
            stream=True,
            temperature=0.0,  # 设置为0以获得最确定的答案
            top_p=0.1        # 设置较小的top_p值以减少随机性
        )

        for chunk in stream:
            if not getattr(chunk, 'choices', None):
                continue

            delta = chunk.choices[0].delta

            if getattr(delta, 'content', None):
                answer_content += delta.content
                
        return answer_content

    def extract_similarity_score(response_text):
        """
        从模型回复中提取一致性分数，转换为整数
        返回1或-1，如果无法解析则返回-1作为默认值
        """
        # 清理响应文本
        cleaned_text = response_text.strip()
        
        # 尝试直接匹配数字
        number_pattern = r'[-]?[1](?![0-9])'
        matches = re.findall(number_pattern, cleaned_text)
        
        if matches:
            try:
                score = int(matches[0])
                if score == 1:
                    return 1
                elif score == -1:
                    return -1
            except ValueError:
                pass
        
        # 查找-1的模式
        if '-1' in cleaned_text:
            return -1
        
        # 如果找到1但没有负号，认为是一致
        if '1' in cleaned_text and '-1' not in cleaned_text:
            return 1
        
        # 如果直接匹配失败，尝试查找关键词
        if '一致' in cleaned_text or '正确' in cleaned_text:
            if '不' in cleaned_text or '非' in cleaned_text:
                return -1  # 不一致或不正确
            else:
                return 1  # 一致且正确
        elif '不一致' in cleaned_text or '不正确' in cleaned_text:
            return -1  # 不一致或不正确
        
        # 如果都无法匹配，返回默认值-1（不一致）
        return -1
    
    # 提取prompt中的实际内容
    prompt_content = extract_prompt_content(prompt)
    
    # 构建prompt，判断模型回答与正确答案的一致性
    evaluation_prompt = f"给你一个个性化query改写任务Question，和一个正确答案Answer，请你判断模型的回答Response是否与Answer一致。若你觉得一致且正确则回答1，若觉得与Answer不一致或思考过程不正确则回答-1。以下是例子1：问题：\"你是资深的搜索行为分析专家，现在给你一条真实的搜索行为，请结合用户信息和query信息完成个性化用户需求理解。\\n为了帮助你完成这项任务，你已经收到以下两类信息：\\n一、用户的个人信息：1.用户的前序搜索历史; 2.用户的前序内容消费行为; 3.用户画像特征。4.用户长期兴趣\\n二、query的历史信息：其他用户搜完该query后最常搜的下一条query。\\n请根据以上信息，判断当前搜索行为是否有个性化的需求理解, 如果有请输出用户的个性化意图；否则输出拒绝改写。\\n输入：\\n\\n查询query：午饭后\\n\\n**用户的个人信息**\\n1)用户的前序搜索历史: 这位用户在搜索「午饭后」前，搜索了以下5个query：\\n - 我中午11点放学用英语怎么说\\n - 一些学生在学校吃午饭\\n - 一些学生在学校吃午饭的英文\\n - 但是我在家里吃午饭\\n - 但是我在家里吃午饭的英文\\n2)用户画像特征:这位用户是男性，年龄在18以下，学历为高中及以下，使用的手机是 android，兴趣是教育/教育培训/基础/影音，居住在山东菏泽。\\n你需要先生成简短的思考过程再给出答案。\"\\n正确答案：\"午饭后英文\"\\n模型的回答：\"<think>学生食堂餐饮，需英文表达</think>{{\\\"source\\\": \\\"用户前序搜索\\\", \\\"personlize\\\": true, \\\"intent\\\": \\\"午饭后怎么做\\\"}}\"\\n你应该回答-1，因为模型的回答的思考过程与模型的改写结果（intent部分）不一致，且intent部分与正确答案不一致\\n\\n以下是例子2：问题：\"你是资深的搜索行为分析专家，现在给你一条真实的搜索行为，请结合用户信息和query信息完成个性化用户需求理解。\\n为了帮助你完成这项任务，你已经收到以下两类信息：\\n一、用户的个人信息：1.用户的前序搜索历史; 2.用户的前序内容消费行为; 3.用户画像特征。4.用户长期兴趣\\n二、query的历史信息：其他用户搜完该query后最常搜的下一条query。\\n请根据以上信息，判断当前搜索行为是否有个性化的需求理解, 如果有请输出用户的个性化意图；否则输出拒绝改写。\\n输入：\\n\\n查询query：万相之王\\n\\n**用户的个人信息**\\n1)用户的前序搜索历史: 这位用户在搜索「万相之王」前，搜索了以下4个query：\\n - 风雪千山春色晚小说免费观看\\n - 千山风雪第24章免费阅读 拒绝改写\\n - 风雪千山春色晚笔趣阁\\n - 周时笙沈晚霜全文阅读\\n2)用户画像特征:这位用户是男性，年龄在25-34，学历为大专，使用的手机是 android，兴趣是影音/书籍阅读/网络，居住在浙江宁波。\\n**query的历史信息**\\n1)query在检索系统内最常更换的query：「万相之王」经常在检索系统内被更换为以下5个Query：\\n - 万相之王最新章节笔趣阁免费阅读\\n - 万相之王八大远古原种\\n - 万相之王世界观太小了\\n - 万相之王小说贴吧\\n - 万相之王起点中文网\\n你需要先生成简短的思考过程再给出答案。\"\\n正确答案：\"万相之王小说\"\\n模型的回答：\"<think>用户习惯免费阅读</think>{{\\\"source\\\": \\\"用户前序搜索、用户画像兴趣\\\", \\\"personlize\\\": true, \\\"intent\\\": \\\"万相之王最新章节笔趣阁免费阅读\\\"}}\"\\n你应该回答1，因为模型的回答中思考与改写结果（intent后面的内容）连贯一致，改写结果与正确答案也一致\\n\\n此外，如果answer为拒绝改写，只有模型的回答中改写结果（intent后面的内容）为拒绝改写才正确，回答1，否则回答-1\\n\\n。以下是需要判断的问题、正确答案和模型的回答：Question:{prompt_content}\\nAnswer：{answer}\\nResponse：{response}\\n。请你只回答1或-1:"
    
    try:
        # 调用API获取回复
        answer_content = get_res(evaluation_prompt)
        # print(prompt_content)
        # print(response)
        # print(answer, answer_content)
        
        # 提取一致性分数
        similarity_score = extract_similarity_score(answer_content)
        
        return similarity_score
        
    except Exception as e:
        # 如果出现任何异常，返回默认值-1
        print(f"处理过程中出错: {str(e)}")
        return -1

def get_similarity_score2(response_q, label_q):
    """
    计算两个query的相似度分数
    
    Args:
        response_q (str): 第一个query
        label_q (str): 第二个query
    
    Returns:
        int: 相似度分数，1表示相似，-1表示不相似
    """
    
    def get_res(prompt):
        client = OpenAI(
            api_key=API_KEY,
            base_url=BASE_URL,
        )
        answer_content = ""
        
        # 创建聊天完成请求，设置温度和top_p以获得最确定的答案
        stream = client.chat.completions.create(
            model="deepseek-chat-0324",
            messages=[
                {"role": "user", "content": prompt}
            ],
            stream=True,
            temperature=0.0,  # 设置为0以获得最确定的答案
            top_p=0.1        # 设置较小的top_p值以减少随机性
        )

        for chunk in stream:
            if not getattr(chunk, 'choices', None):
                continue

            delta = chunk.choices[0].delta

            if getattr(delta, 'content', None):
                answer_content += delta.content
                
        return answer_content

    def extract_similarity_score(response_text):
        """
        从模型回复中提取相似度分数，转换为整数
        返回1或-1，如果无法解析则返回-1作为默认值
        """
        # 清理响应文本
        cleaned_text = response_text.strip()
        
        # 尝试直接匹配数字
        number_pattern = r'[-]?[1](?![0-9])'
        matches = re.findall(number_pattern, cleaned_text)
        
        if matches:
            try:
                score = int(matches[0])
                if score == 1:
                    return 1
                elif score == -1:
                    return -1
            except ValueError:
                pass
        
        # 查找-1的模式
        if '-1' in cleaned_text:
            return -1
        
        # 如果找到1但没有负号，认为是相似
        if '1' in cleaned_text and '-1' not in cleaned_text:
            return 1
        
        # 如果直接匹配失败，尝试查找关键词
        if '相似' in cleaned_text:
            if '不' in cleaned_text or '非' in cleaned_text:
                return -1  # 不相似
            else:
                return 1  # 相似
        elif '不相似' in cleaned_text:
            return -1  # 不相似
        
        # 如果都无法匹配，返回默认值-1（不相似）
        return -1
    
    # 构建prompt，明确只要求1或-1
    prompt = f"请你分析以下两个query的相似度，若你觉得二者是相似的则回答1，若觉得二者是不相似的则回答-1。以下是一些例子：query1:海狗丸的功效与作用。query2:海狗丸的功效与作用，答案为相似，回答1；query1:天才与白痴许冠文国语。query2:天才与白痴电影，答案为相似，回答1；query1:大众高尔夫。query2:高尔夫车，答案为相似，回答1；query1:雍正王朝电视剧全集56集完整版。query2:雍正王朝免费在线观看，答案为相似，回答1；query1:苏烟多少钱一包。query2:聊城苏烟价格，答案为相似，回答1；query1:拒绝改写。query2:上海何健麒，答案为不相似，回答-1；query1:吴映萱一队还是二队乒乓球。query2:吉林吴映萱，答案为不相似，回答-1；query1:树木图片。query2:树木小说，答案为不相似，回答-1；query1:白雪石山水画多少钱一平尺。query2:白雪石画家简介，答案为不相似，回答-1；query1:高尔夫球为什么是贵族运动。query2:高尔夫 运动，答案为不相似，因为query1相较于query2太过细节，回答-1。以下是需要判断相似度的query：query1:{response_q}。query2:{label_q}。请你只回答1或-1:"
    
    try:
        # 调用API获取回复
        answer_content = get_res(prompt)
        
        # 提取相似度分数
        similarity_score = extract_similarity_score(answer_content)
        
        return similarity_score
        
    except Exception as e:
        # 如果出现任何异常，返回默认值-1
        print(f"处理过程中出错: {str(e)}")
        return -1



# 测试函数
if __name__ == "__main__":
    # 测试用例
    test_cases = [
        ("李白", "王者荣耀李白"),
        ("苹果", "橙子"),
        ("北京", "北京市")
    ]
    
    for response_q, label_q in test_cases:
        score = get_similarity_score(response_q, label_q)
        print(f"Query1: {response_q}")
        print(f"Query2: {label_q}")
        print(f"相似度分数: {score}")
        print("-" * 30)