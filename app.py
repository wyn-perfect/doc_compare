
import os
import json
from datetime import datetime
from dimension_generation import extract_questions_and_focuses_from_json,save_dimension
from designer import generate_search_queries
from agents import quantitative_comparison_agent,attitudinal_viewpoint_agent,substantive_comparison_agent,compare_conclusion_llm,compare_dimension_summary_llm
from rm import  save_results_to_json

# ---------------------- 工具函数 ----------------------
def save_json(data, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def load_json(load_path):
    if not os.path.exists(load_path):
        print(f"❌ 文件不存在: {load_path}")
        return None
    with open(load_path, "r", encoding="utf-8") as f:
        return json.load(f)        

# ---------------------- 阶段 1: 生成对比维度 ----------------------
def generate_dimensions(json_path):
    if not os.path.exists(json_path):
        print(f"❌ 找不到文件路径: {json_path}")
        return []

    print(f"\n🧭 加载文章分解后的结构文件：{json_path}")
    questions_and_focuses = extract_questions_and_focuses_from_json(json_path)
    if not questions_and_focuses:
        print("❌ 没有提取到任何问题和关注角度")
        return []

    all_dimensions = []
    for main_question, focus_list in questions_and_focuses:
        print(f"🔍 处理主问题：{main_question} | 关注角度：{focus_list}")
        dim_list = save_dimension(main_question, focus_list)
        if dim_list:
            print(f"✅ 已生成 {len(dim_list)} 条维度记录")
            all_dimensions.append({
                "main_question": main_question,
                "dimensions": dim_list
            })
            #all_dimensions.append((main_question, dim_list))
        else:
            print("❌ 生成对比维度失败")
    return all_dimensions

# ---------------------- 阶段 2: 生成检索链 (Chain of Action) ----------------------
def generate_chain_of_action(main_question):
    dimension_path = f"/Users/wangyini/Desktop/code/compare/dimension/{main_question}/dimension.json"
    if not os.path.exists(dimension_path):
        print(f"❌ 对比维度文件不存在：{dimension_path}")
        return {}
    return generate_search_queries(dimension_path,main_question)



# ---------------------- 阶段 3: 调用智能体执行对比分析 ----------------------
def run_agents(main_question, chain_of_action,title):
    results = []
    for compare_question, sub_queries in chain_of_action.items():
        print(f"\n🧩 对比问题维度: {compare_question}")
        sub_results = []
        for idx, sub in enumerate(sub_queries, start=1):
            try:
                if sub["comparison_type"] == "Quantitative Comparison":
                    res = quantitative_comparison_agent(sub["chinese_query"], sub["english_query"],title)
                elif sub["comparison_type"] == "Attitudinal-Viewpoint":
                    res = attitudinal_viewpoint_agent(sub["chinese_query"], sub["english_query"],title)
                else:
                    res = substantive_comparison_agent(sub["chinese_query"], sub["english_query"],title)
            except Exception as e:
                print(f"❌ 智能体执行出错：{e}")
                res = {"error": str(e)}

            sub_results.append({
                "sub_query": sub,
                "analysis_result": res
            })
            print(f"  ✅ 完成子问题 {idx}/{len(sub_queries)}")
        # 这边再写一个就是把每个对比维度的结论都保存起来
        print("完成某对比问题维度分析，正在保存结果...")
        results.append({
            "compare_question": compare_question,
            "sub_results": sub_results
        })

    save_path = f"/Users/wangyini/Desktop/code/compare/results/{main_question}_results.json"
    save_json(results, save_path)
    print(f"\n✅ 分析结果已保存至：{save_path}")
    return results


def summarize_dimensions_and_save(main_question: str, dim_mapping: dict, media_conclusions: list):
    results = []  # 本主问题最终输出
    
    for dim_item in media_conclusions:
        compare_question = dim_item.get("compare_question", "")
        dimension = dim_mapping.get(compare_question, "未定义维度")
        sub_results = dim_item.get("sub_results", [])

        # 维度总结
        dimension_summary = compare_dimension_summary_llm(
            main_question=main_question,
            dimension=dimension,
            compare_question=compare_question,
            sub_results=sub_results
        )

        results.append({
            "main_question": main_question,
            "compare_question": compare_question,
            "dimension": dimension,
            "dimension_summary": dimension_summary
        })

    # 保存 JSON
    
    save_path = f"/Users/wangyini/Desktop/code/compare/conclusion_dimension/{main_question}.json"
    save_json(results, save_path)

    print(f"📌 已保存维度总结结果至：{save_path}")
    return results



# ---------------------- 主流程入口 ----------------------
def main():
    print("🚀 启动多文档对比分析流程")
    title = "日本政经变局有惊无险，中日关系企稳回升"
    # ===== 多文件输入 =====
    input_files = [
        "/Users/wangyini/Desktop/code/compare/data/韩国政局牵动美日韩“同盟化”_frame.json",
        "/Users/wangyini/Desktop/code/compare/data/日本政经变局有惊无险，中日关系企稳回升_frame.json",
        "/Users/wangyini/Desktop/code/compare/data/也门局势骤然紧张，以色列恐开辟“第五战线”_frame.json",
    ]
    # for json_path in input_files:
    #json_path = "/Users/wangyini/Desktop/code/storm-branch/storm/results/share/arc/frame/加沙是巴勒斯坦人的加沙_frame.json"
    # json_path = "/Users/wangyini/Desktop/code/compare/data/韩国核电出口或受政局动荡影响_frame.json"
    json_path = input_files[1]
    dimension_data = generate_dimensions(json_path)
    dim_output_path = f"/Users/wangyini/Desktop/code/compare/all_dimensions/日本政经变局有惊无险，中日关系企稳回升.json"
    save_json(dimension_data, dim_output_path)
    #dim_output_path = f"/Users/wangyini/Desktop/code/compare/all_dimensions/{title}.json"
    #dimension_data = load_json(dim_output_path)
    # print(dimension_data)

    
    # dimension_data 保存成json 
    # 保存 但是这个json的命名 最好有区分度 save_json(dimension_data, "/Users/wangyini/Desktop/code/compare/all_dimension/json")
    # 然后在解析这个json
    
    report = ""
    # 遍历每个主问题及其对应的维度列表
    #for main_question,_ in dimension_data:
    for item in dimension_data:
        main_question = item["main_question"]
        dim_list = item["dimensions"]

        print(main_question)
        chain_of_action,dim_mapping = generate_chain_of_action(main_question)
        if not chain_of_action:
            print(f"❌ 无法生成检索链: {main_question}")
            continue


        media_conclusions = run_agents(main_question, chain_of_action,title)
        #------------------------------------------------------------
        # 这边还有个 对比维度结论智能体
        dimension_summaries = summarize_dimensions_and_save(main_question, dim_mapping, media_conclusions)
        result = compare_conclusion_llm(main_question,dim_mapping,  media_conclusions)
        report += f"\n=== 主问题: {main_question} ===\n{result}\n"

    output_dir = "/Users/wangyini/Desktop/code/compare/report/"
    os.makedirs(output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = os.path.join(output_dir, f"final_conclusions_{timestamp}.txt")
    # 写入文件
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"\n✅ 综合结论已保存至：{output_path}")

    print("\n🎯 全流程执行完毕")


if __name__ == "__main__":
    main()





# def main():
#     #------------------------- 生成对比维度----------------------------------
#     json_path = "/Users/wangyini/Desktop/code/storm-branch/storm/results/share/arc/frame/加沙是巴勒斯坦人的加沙_frame.json"  # 替换为实际的 JSON 文件路径
    
#     questions_and_focuses = extract_questions_and_focuses_from_json(json_path)
#     if not questions_and_focuses:
#         print("❌ 没有提取到任何问题和关注角度")
#         return

#     for main_question, focus_list in questions_and_focuses:
#         print(f"🔍 处理主问题：{main_question} | 关注角度：{focus_list}")
#         dim_list = save_dimension(main_question, focus_list)
#         if dim_list:
#             print(f"✅ 已生成对比维度清单，包含 {len(dim_list)} 条记录")
#         else:
#             print("❌ 生成对比维度清单失败")

#     for main_question, focus_list in questions_and_focuses:
#         # 针对这个论文单元片段 主问题
#         #dimension_file = f"/Users/wangyini/Desktop/code/compare/dimension/{main_question}/dimension.json"
#         chain_of_action = generate_search_queries(f"/Users/wangyini/Desktop/code/compare/dimension/{main_question}/dimension.json")
#         # === Step 3: 遍历主问题 ===
#         for compare_question, sub_queries in chain_of_action.items():
#             print(f"\n🧩 Processing main question: {main_question}")
#             sub_results = []
#             for idx, sub in enumerate(sub_queries, start=1):
#                 print(f"  ├─ ({idx}) {sub['chinese_query']}")
#                 if(sub["comparison_type"]=="Quantitative Comparison"):
#                     res = quantitative_comparison_agent(sub["chinese_query"],sub["english_query"])
#                 elif(sub["comparison_type"]=="Attitudinal-Viewpoint"):
#                     res = attitudinal_viewpoint_agent(sub["chinese_query"],sub["english_query"])
#                 else: # (sub["comparison_type"]=="Substantive Comparison"):
#                     res = substantive_comparison_agent(sub["chinese_query"],sub["english_query"])
                
#                 sub_results.append({
#                     "sub_query": sub,
#                     "analysis_result": res
#                 })
        
                







        
    