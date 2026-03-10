# input : 对比维度的问题
# output: 针对这个问题 设计了检索条目 每个检索条目侧重不同的对比内容（文本数值型，观点态度型，opencompare 型）
from openai import OpenAI
import re
from rm import TavilySearchRM , save_results_to_json
from typing import List, Dict, Tuple
import json

from typing import List
# model = "Qwen2.5-7B-Instruct"
# client = OpenAI(
#     base_url="http://192.168.200.211:8000/v1",  # 修改为你本地模型的地址
#     api_key="qwen2.5-7b"
# )
# model = 'gpt-4'
# client = OpenAI(
#     base_url='http://chatapi.littlewheat.com/v1',
#     api_key='sk-G3PsDts9TMYJG3Qqz4AUdZ7ggde0hrWAeTbZUBMqcEH3vQIq',
    
# )
model="qwen3-32B"
client = OpenAI(
    base_url="http://192.168.200.212:8500/v1",  # 修改为你本地模型的地址
    api_key="qwen2.5-7b",
)



# 生成对比维度（以问题的形式）
def chain_of_action(compare_dim: str, dimension: str):
    try:
        # 构造 prompt
        oneshot_example = """
        【示例】
        子问题：特朗普的加沙治理方案是否更多服务于以色列安全利益？  
        对比维度：对比策略重心

        检索条目1（中文）：以色列总理是否公开支持“特朗普加沙计划”？  
        检索条目1（英文）："Israeli Prime Minister" "Trump Gaza plan" support OR endorsement after January 2024  
        对比类型："Attitudinal-Viewpoint"

        检索条目2（中文）：2023年与2024年美国对以色列的军事援助金额有何变化？  
        检索条目2（英文）：US military aid to Israel 2023 vs 2024 after "Trump Gaza proposal"  
        对比类型："Quantitative Comparison"

        检索条目3（中文）：“特朗普加沙治理方案”与拜登政府中东战略在区域安全目标上有何不同？  
        检索条目3（英文）："Trump Gaza governance proposal" vs "Biden Middle East strategy" regional security objectives  
        对比类型："Substantive Comparison"

        检索条目4（中文）：卡塔尔和埃及对“特朗普加沙计划”的官方立场有何差异？  
        检索条目4（英文）："Qatar government" vs "Egypt government" official statement "Trump Gaza plan"  
        对比类型："Attitudinal-Viewpoint"

        """

        prompt = f"""
        你正在为一个多智能体对比分析系统生成一个“对比推理链”。推理链的每一步将被分发给一个专用智能体（量化型、立场型或政策内容型），用于从互联网检索证据并生成对比结论。
        生成的检索条目应按逻辑顺序排列，形成 step-by-step 推理链

        给定
        - 对比性的问题：{compare_dim}
        - 对比维度：{dimension}
        请你围绕这个问题构建一个“对比推理链”;生成若干条搜索检索式，用于获取支持对比分析的外部信息。
        对于每一条检索式要求：
        1. 检索条目必须，上下文完整、可单独理解，也适用于搜索引擎检索；
        2. 聚焦一个**单一、明确的对比点**，便于一个智能体独立处理；
        3. 每条请为其分配一个对应的对比类型，类型包括以下三种简化类别：
        - "Quantitative Comparison"：适用于数字、时间、频率、规模、百分比、趋势等可量化数据；
        - "Attitudinal-Viewpoint"：适用于立场、态度、情绪、支持/反对、媒体报道倾向、官方表态；
        - "Substantive Comparison"：适用于政策文本、法律条款、方案机制、治理结构等实质内容的直接对比。

        【重要】生成的检索条目应构成一条逻辑递进的推理链，顺序体现分析步骤

        下面是个示例:
        {oneshot_example}
        参考上面的示例格式，生成对比推理链

        输出格式如下：
        检索条目1（中文）：XXX
        检索条目1（英文）：XXX
        对比类型："Quantitative Comparison | Attitudinal-Viewpoint | Substantive Comparison" 三选一

        检索条目2（中文）： XXX
        检索条目2（英文）： XXX
        对比类型："Quantitative Comparison | Attitudinal-Viewpoint | Substantive Comparison"三选一

        检索条目3（中文）： XXX
        检索条目3（英文）： XXX
        对比类型："Quantitative Comparison | Attitudinal-Viewpoint | Substantive Comparison"三选一

        ...

        检索条目n（中文）： XXX
        检索条目n（英文）： XXX
        对比类型："Quantitative Comparison | Attitudinal-Viewpoint | Substantive Comparison"三选一
        
        列出最有助于对比的2-3条，不要超过3条。 请严格按照上面的输出格式进行输出,不要输出其他解释等内容。
        请注意检索条目不要超过3条。
        """

        messages = [
            {"role": "system", "content": (
            "你是一个对比分析专家，擅长将复杂问题转化为可执行的外部信息检索策略。"
            "你的任务是根据给定的子问题和对比维度，生成对比推理链，生成中英双语的高质量检索条目，用于支持多智能体对比分析系统。"
        )},
            {"role": "user", "content": prompt}
        ]

        chat_response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.01,
            extra_body={
            "top_k": 20,
            "chat_template_kwargs": {
                "enable_thinking": False
            }
            }
        )

        answer = chat_response.choices[0].message.content.strip()
        print(f"\n✅ 生成的对比推理链结果：\n{answer}")
        return answer


    except Exception as e:
        print(f"❌ LLM 生成失败：{e}")
        return None

def extract_queries(text: str):
    # 正则模式：匹配一条完整的条目+类型组合（跨行）
    #pattern = r"检索条目\d+[:：]\s*(.+?)\s*[\r\n]+对比类型[:：]\s*\"?(.+?)\"?(?:\n|$)"
    pattern = r"检索条目\d+（中文）[:：]\s*(.+?)\s*\n检索条目\d+（英文）[:：]\s*(.+?)\s*\n对比类型[:：]\s*\"?(.+?)\"?(?:\n|$)"
    matches = re.findall(pattern, text.strip(), re.MULTILINE)

    # if matches:
    #     results = [{"query": q.strip(), "action": d.strip()} for q, d in matches]
    #     return results
    if matches:
        results = [
            {
                "chinese_query": zh.strip(),
                "english_query": en.strip(),
                "comparison_type": typ.strip()
            }
            for zh, en, typ in matches
        ]
        return results
    else:
        print("❌ 正则匹配未找到任何检索条目与对比类型")
        return []
    

def extract_compare_dim(json_path: str):
    """
    从指定 JSON 文件中提取 (主问题, 分析角度) 对。
    
    :param json_path: JSON 文件路径
    :return: compare_dim
    json的里面的格式“
    [{
        "subquestion": "问题内容（子问题）",
        "dimension": "分析维度（如对比利益重心、对比政策演变等）",
        "documents": [ ... ]  // 与该子问题相关的文档信息
    },
    {
    }

]
    """
    results = []
    
    try:
        with open(json_path, 'r', encoding='utf-8-sig') as f:
            data = json.load(f)

        for item in data:
            subquestion = item.get("subquestion", "").strip()
            dimension = item.get("dimension", "").strip()
            
            if subquestion and dimension:
                results.append({
                    "subquestion": subquestion,
                    "dimension": dimension
                })
        print(f"✅ 从 JSON 中提取到 {len(results)} 条对比维度")
        return results

    except Exception as e:
        print(f"❌ extract_questions_and_focuses_from_json 出错：{e}")
        return results



# 生成搜索查询
def generate_search_queries(json_path: str,main_question):
    
    com_dims = extract_compare_dim(json_path)
    print(f"✅ 提取到的对比维度：{com_dims}"    )
    # 以 subquestion 为 key 的结果字典
    result = {}
    dim_mapping = {} # {subquestion: dimension}

    for item in com_dims:
        subquestion = item['subquestion']
        dimension = item['dimension']
        dim_mapping[subquestion] = dimension  # 保存映射
        
        # 生成对比推理链
        response_init = chain_of_action(subquestion, dimension)
        print(f"✅ LLM 初始响应：\n{response_init}")
        #response = extract_queries(response_init)

        # 解析为结构化条目列表
        if not response_init:
            print(f"⚠️ LLM 未返回内容，跳过：{subquestion}")
            parsed = []
        else:
            parsed = extract_queries(response_init) or []

        # 如果同一 subquestion 多次出现，合并其检索条目
        if subquestion in result:
            result[subquestion].extend(parsed)
        else:
            result[subquestion] = parsed

        #result.append(response)
    path = f"/Users/wangyini/Desktop/code/compare/chain_generation/{main_question}"
    save_results_to_json(result, json_dir=path, json_file="chain_new.json")
    return result, dim_mapping


#generate_search_queries("/Users/wangyini/Desktop/code/compare/dimension/特朗普为何提出加沙治理方案？/dimension.json")

