from openai import OpenAI
import re
from rm import TavilySearchRM , save_results_to_json
from typing import List, Dict, Tuple
import json
TAVILY_API_KEY = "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" 


from typing import List
#model = "Qwen2.5-7B-Instruct"
# client = OpenAI(
#     base_url="http://192.168.200.211:8000/v1",  # 修改为你本地模型的地址
#     api_key="qwen2.5-7b"
# )
# model = 'gpt-4'
# client = OpenAI(
#     base_url='http://chatapi.littlewheat.com/v1',
#     api_key='sk-G3PsDts9TMYJG3Qqz4AUdZ7ggde0hrWAeTbZUBMqcEH3vQIq',
    
# )


model = "qwen3-32B"
client = OpenAI(
    base_url = "http://192.168.200.212:8500/v1",
    api_key="qwen3-32b"
)



def extract_questions_and_focuses_from_json(json_path: str) -> List[Tuple[str, List[str]]]:
    """
    从指定 JSON 文件中提取 (主问题, 分析角度) 对。
    
    :param json_path: JSON 文件路径
    :return: List of (main_question, focus_list) 元组
    """
    results = []
    
    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        analysis_parts = data.get("分析部分", [])
        if not analysis_parts:
            print("❌ 没有找到 '分析部分'")
            return results

        for idx, part in enumerate(analysis_parts, start=1):
            question = part.get("问题")
            focus_list = part.get("分析角度")

            if not question or not focus_list:
                print(f"⚠️ 第 {idx} 项缺失 '问题' 或 '分析角度'，已跳过")
                continue

            results.append((question.strip(), [f.strip() for f in focus_list]))

        return results

    except Exception as e:
        print(f"❌ extract_questions_and_focuses_from_json 出错：{e}")
        return results





# 生成对比维度（以问题的形式）
def dim_generation(main_question: str, focus_list: List[str],):
    try:
        # 构造关注角度字符串
        if len(focus_list) == 1:
            focus_text = f"关注角度：{focus_list[0]}"
        else:
            joined_focuses = "、".join(focus_list)
            focus_text = f"关注角度包括：{joined_focuses}"

        # 构造 prompt
        oneshot_example = """
        【主问题】特朗普为何提出加沙治理方案？  
        【关注角度】地缘政治考量

        生成的子问题及其对比维度：

        1. 特朗普提出加沙治理方案的主要地缘政治动机是什么？  
        对比维度：对比战略动机

        2. 特朗普加沙治理方案是否优先考虑以色列国家安全？
        对比维度：对比偏向性

        3.其他国家是否也提出过加沙治理方案？这些方案与特朗普版本的地缘政治目的有何不同？
        对比维度：对比目标广度

        4.与奥巴马政府的中东政策相比，特朗普加沙治理方案在地缘影响力方面有哪些变化？
        对比维度：对比历时性

        5.特朗普的加沙治理方案是否更关注美国自身战略利益，而非地区整体稳定？
        对比维度：对比策略重心

        

        """
        prompt = f"""
        主问题：{main_question}
        关注角度：{focus_text}  
        
        请根据主问题和其关注角度，生成若干个“可检索型“ 且可以用于文献/观点对比分析的子问题（对比维度）。
        子问题应紧扣主问题的核心议题，同时从关注角度出发，引导发现具有对比价值的视角或差异点。

        要求如下：
        1. 子问题应可直接用于 Google 或学术数据库检索；每个子问题应是一个独立、自然的问题，语义完整、可单独理解
        2. 每个子问题应聚焦于一个具体、明确、可比较的方面；
        3. 子问题应紧扣主问题的核心逻辑；
        4. 子问题可以以“关注角度”作为观察视角，引导发现对比性差异；
        5. 子问题适合通过不同文献进行观点、事实或立场的对比；
        6. 请注意至少生成3个，不超过5个。

        下面是个示例:
        {oneshot_example}
        参考上面的示例格式，生成子问题。

        输出格式如下：
        1. XXX
           对比维度：XXX
        2. XXX
           对比维度：XXX
        3. XXX
           对比维度：XXX
        ...
        n. XXX
           对比维度：XXX


        请严格按照上面的输出格式进行输出,不要输出其他解释等内容，不得超过5条。
        """

        messages = [
            {"role": "system", "content": "你是一个专业的对比维度生成器，负责根据给定的线索生成对比维度。"},
            {"role": "user", "content": prompt}
        ]

        chat_response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.01,
            #extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )

        answer = chat_response.choices[0].message.content.strip()
        print(f"✅ 生成的对比维度：\n{answer}")
        return answer

    except Exception as e:
        print(f"❌ Error in dim_generation(main_question={main_question}, focus={focus_text}): {e}")
        return None

# 正则匹配抽取子问题列表和对比维度

def extract_subquestions(text: str):
    pattern = r"\d+\.\s*(.+?)\s*对比维度：(.+?)(?:\n|$)"

    matches = re.findall(pattern, text, re.DOTALL)
    # 转换为结构化格式
    if  matches:
        results = [{"question": q.strip(), "dimension": d.strip()} for q, d in matches]
        return results
    else:
        print("❌ 正则匹配未找到任何子问题")
        return []
    
    



# ================================
# 三、构建子问题的对比检索数据库
# ================================
def save_dimension(main_question: str, focus_list: List[str]):
    print(f"🔍 正在生成子问题与维度 for: {main_question} | focus: {focus_list}")

    raw_output = dim_generation(main_question, focus_list)
    
    if raw_output is None:
        print("❌ 未生成任何对比维度")
        return
    #print(f"生成的子问题与维度：\n{raw_output}")
    subquestions = extract_subquestions(raw_output)
    print(subquestions) 
    if not subquestions:
        print("❌ 正则抽取失败")
        return

    # 构造仅含 subquestion + dimension 的结果
    results = []
    for idx, item in enumerate(subquestions, 1):
        print(f"{idx}. {item['question']}\n   对比维度：{item['dimension']}")
        results.append({
            'main_question': main_question,
            "subquestion": item["question"],
            "dimension": item["dimension"]
        })
    # 保存为 dimension.json
    out_dir = f"/Users/wangyini/Desktop/code/compare/dimension/{main_question}"
    save_results_to_json(results, json_dir=out_dir, json_file="dimension.json")
    print(f"💾 已保存到：{out_dir}/dimension.json")

    return results


# 再写个主函数 从某个指定的json文件中读取主问题和关注角度
def main():
    json_path = "/Users/wangyini/Desktop/code/storm-branch/storm/results/share/arc/frame/加沙是巴勒斯坦人的加沙_frame.json"  # 替换为实际的 JSON 文件路径
    # json_path = "/Users/wangyini/Desktop/code/storm-branch/storm/results/share/arc/frame/美日打造“新黄金时代”成算几何?_frame.json"
    # json_path = "/Users/wangyini/Desktop/code/storm-branch/storm/results/share/arc/frame/韩国核电出口或受政局动荡影响_frame.json"
    questions_and_focuses = extract_questions_and_focuses_from_json(json_path)

    if not questions_and_focuses:
        print("❌ 没有提取到任何问题和关注角度")
        return

    for main_question, focus_list in questions_and_focuses:
        print(f"🔍 处理主问题：{main_question} | 关注角度：{focus_list}")
        dim_list = save_dimension(main_question, focus_list)
        if dim_list:
            print(f"✅ 已生成对比维度清单，包含 {len(dim_list)} 条记录")
        else:
            print("❌ 生成对比维度清单失败")

if __name__ == "__main__":
    main()





