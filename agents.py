import os
import json
from typing import List, Dict, Tuple, Union, Optional
import numpy as np
import re
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
import torch
import gc
from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langchain.agents import create_agent



from rm import TavilySearchRM , save_results_to_json
TAVILY_API_KEY = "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"
#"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" 

encoder = SentenceTransformer("./qwen3-embedding-0.6b")


# ========= 数学工具 =========
@tool
def add(a: float, b: float) -> float:
    """返回 a + b"""
    return a + b

@tool
def sub(a: float, b: float) -> float:
    """返回 a - b"""
    return a - b

@tool
def mul(a: float, b: float) -> float:
    """返回 a * b"""
    return a * b

@tool
def div(a: float, b: float) -> float:
    """返回 a / b"""
    if b == 0: raise ValueError("除数不能为 0")
    return a / b

math_tools = [add, sub, mul, div]


# model = "Qwen2.5-7B-Instruct"
# client = OpenAI(
#     base_url="http://192.168.200.211:8000/v1",  # 修改为你本地模型的地址
#     api_key="qwen2.5-7b"
# )


model="qwen3-32B"
client = OpenAI(
    base_url="http://192.168.200.212:8500/v1",  # 修改为你本地模型的地址
    api_key="qwen2.5-7b",
)


llm = ChatOpenAI(
    model_name="gpt-4",  # 模型名称，需与服务支持的一致
    api_key="sk-G3PsDts9TMYJG3Qqz4AUdZ7ggde0hrWAeTbZUBMqcEH3vQIq",  # 你的API密钥
    base_url="http://chatapi.littlewheat.com/v1",  # 你的自定义API地址
    temperature=0.01,  # 可根据需要调整随机性
)


# ========= 工具函数 =========
def handle_non_serializable(obj):
    return "non-serializable contents"  # mark the non-serializable part

def dump_json(obj, file_name, encoding="utf-8"):
    os.makedirs(os.path.dirname(file_name), exist_ok=True)
    with open(file_name, 'w', encoding=encoding) as fw:
        json.dump(obj, fw, default=handle_non_serializable,ensure_ascii=False,indent=4)


def load_db(db_json_path: str) -> List[Dict]:
    """加载对比文档数据库（上一阶段的 search_results_db 生成的 JSON）。
    期望结构：
    [
      {
        "subquestion": "...",
        "dimension": "...",
        "documents": [ { ... }, ... ]
      },
      ...
    ]
    """
    if not os.path.exists(db_json_path):
        raise FileNotFoundError(f"找不到数据库文件：{db_json_path}")
    with open(db_json_path, "r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("数据库 JSON 顶层结构应为 list。")
    return data


def collect_snippets_from_original(file_path: str, snippet_chunk_size: int = 500):
    """
    从原始文本文件加载内容，并根据 RecursiveCharacterTextSplitter 规则分割成片段。
    """
    with open(file_path, "r", encoding="utf-8") as f:
        raw_text = f.read().strip()

    if not raw_text:
        print(f"[警告] 文件内容为空: {file_path}")
        return []

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=snippet_chunk_size,
        chunk_overlap=0,
        length_function=len,
        is_separator_regex=False,
        separators=[
            "\n\n", "\n", ".", "\uff0e", "\u3002",
            ",", "\uff0c", "\u3001", " ", "\u200B", ""
        ],
    )

    print(f"正在分割原文：{file_path}")
    snip_original = text_splitter.split_text(raw_text)
    print(f"分割完成，共 {len(snip_original)} 个片段")

    snip_original = [s.strip() for s in snip_original if s.strip()]
    return snip_original


def join_result_snippets(results, sep="\n") -> str:
    if not results:
        return ""
    return sep.join(
        s.strip() if isinstance(s, str) else str(s)
        for s in results[0].get("result", [])
        if (isinstance(s, str) and s.strip()) or not isinstance(s, str)
    )

def strip_think_content(text: str) -> str:
    """
    去除模型返回中的 <think> ... </think> 部分，仅保留最终回答
    """
    if not text:
        return ""
    
    # 定位最后一个 </think>
    match = re.search(r'</think>', text, re.IGNORECASE)
    
    if match:
        cleaned = text[match.end():].strip()
        return cleaned
    
    # 如果没有 think 标签，直接返回原文
    return text.strip()

class SearchCollectedInfo:
    """查找与条目最相关的片段"""
    def __init__(
        self, 
        collected_snippets: List[str], 
        encoded_snippets: Optional[np.ndarray] = None,
        search_top_k: int = 5,
        language: Optional[str] = "zh",
        file_path: Optional[str] = None,
        encoder: Optional[SentenceTransformer] = None  # ✅ 新增参数
    ):
        # 新增一个中英文判断参数 如果是英文就用英文模型 如果是中文就用中文模型
        #self.encoder =  SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")
        # self.encoder =  SentenceTransformer("./qwen3-embedding-0.6b")
        if encoder is not None:
            self.encoder = encoder
        # if language == "zh":
        #     #self.encoder = SentenceTransformer('BAAI/bge-base-zh-v1.5')
        #     self.encoder = SentenceTransformer("Qwen/Qwen3-Embedding-8B")
        # else:
        #     self.encoder = SentenceTransformer('BAAI/bge-base-en-v1.5')
        self.collected_snippets = collected_snippets or []
        self.search_top_k = search_top_k 
        self.file_path = file_path
        self.history: List[dict] = []
        # 允许外部传入已编码向量；否则现算
        self.encoded_snippets = (
            encoded_snippets
            if encoded_snippets is not None
            else (self.encoder.encode(self.collected_snippets, show_progress_bar=False,normalize_embeddings=True)
                  if self.collected_snippets else np.array([]))
        )

    def search(self, queries: Union[List[str], str]): 
        """
        返回：List[{"query": str, "result": List[str]}]
        - result 即该 query 的 Top-K 片段（按相似度由高到低）
        - 若 auto_dump 且设置了 file_path，则把 self.history 写入 JSON
        """
        
        instruction = "为这个句子生成表示以用于检索相关文章："

        selected_snippets = [] 
        if type(queries) is str: 
            queries = [queries]
        for query in queries: 
            encoded_query = self.encoder.encode(instruction+query, show_progress_bar=False,normalize_embeddings=True) 
            
            # 检查encoded_query和encoded_snippets是否为空
            if len(encoded_query) == 0 or len(self.encoded_snippets) == 0:
                if len(self.encoded_snippets) == 0: 
                    print ("------------------------ snippt是空的-----------------------")
                print(f"Encoded query or snippets are empty for query: {query}, skipping this query.")
                continue  # 跳过当前查询，继续处理下一个查询


            sim = cosine_similarity([encoded_query], self.encoded_snippets)[0]
            top_idx = np.argsort(sim)[-self.search_top_k:][::-1].tolist()
            top_snippets = [self.collected_snippets[i] for i in top_idx]
            # 关键修改：result 用“列表”装 Top-K 片段
            query_results = {"query": query, "result": top_snippets}
            self.history.append(query_results)
        if self.file_path:
            dump_json(self.history, self.file_path)
        return self.history 
        
        



#============================专门智能体============================
# 专门处理"Textual-Numerical"（文本-数值型）

# 函数：根据query 构造对比数据库 找到最相关的片段
def compare_db(query: str, language: str,search_k:int=5):
    #1. 先根据query 构建数据库
    # === 使用 Tavily 搜索构建对比文档 ===
    tavily = TavilySearchRM(k=search_k, tavily_search_api_key=TAVILY_API_KEY)
    
    try:
        print(f"🌐 正在检索：{query}")
        docs = tavily.forward(query_or_queries=query,language=language)
        json_file_path = f"/Users/wangyini/Desktop/code/compare/query_db/{query}"
        save_results_to_json(docs, json_dir=json_file_path,json_file="contrast_db.json")
        collected_snippets: List[str] = []
        for doc in docs:
            collected_snippets.extend([str(s) for s in doc["webpage_snippets"]])
        # 对collected_snippets 去重 & 去空
        uniq, seen = [], set()
        for s in collected_snippets:
            s = s.strip()
            if not s or s in seen:
                continue
            seen.add(s)
            uniq.append(s)
        print(f"检索到 {len(uniq)} 个片段")
        return uniq
    except Exception as e:
        print(f"❌ 检索失败: {query} | error: {e}")
        return None

def quantitative_comparison_llm(context_original: str, context_contrast: str, query: str) -> str:
    try:
        system_msg = (
            "你是一名专业的量化政策分析师，擅长从给定文本中发现、提取并整合所有与用户查询相关的可量化信息（如数字、金额、时间、百分比、频率、规模等），并进行必要的加减乘除计算，并进行清晰、严谨的对比分析。"
            "你的任务是基于给定文本，对查询进行精确的量化对比分析。"
            )
        tools = math_tools
        llm_agent = create_agent(
            model=llm,      # ⭐你的 LLM 对象 (保持原样)
            tools=tools,
            system_prompt=system_msg
        )

        # === 用户指令 ===
        prompt = f"""
        你将分析来自不同来源的文本片段（可能包含主文档与外部材料，也可能全部来自同一来源），
        目标是提取与“用户查询”相关的所有量化信息（如数字、金额、时间、百分比、频率、规模等），"并进行必要的加减乘除计算，确保结果严谨、可验证。"严格根据材料下进行严谨的对比分析。
        你将分析以下两组文本：
        "- **原始上下文**：来自待分析的主文档；\n"
        "- **补充上下文**：来自外部检索的补充材料。\n\n"
        "请遵循以下原则：\n"
        "1. **以回答查询为目标**：只要任一文本中包含相关量化数据，就应提取并用于分析；\n"
        "2. **全面整合信息**：若多处提到同一指标，合并或对比不同来源的数据；\n"
        "3. **进行有意义的比较**：如时间变化、比例差异、规模对比或趋势变化、主体差异、等等；如果有差值 可以计算具体差值或者是比例差异；\n"
        "4. **处理不确定性**：若单位不一致、口径模糊或数据冲突，说明情况并避免强行计算；\n"
        "5. **输出为一段连贯的自然语言分析**，开头直接回应查询，中间呈现数据与关系，结尾简要总结"

        【用户查询】
        {query}

        【原始上下文】（来自主文档）
        {context_original if context_original.strip() else "无相关内容"}

        【补充上下文】（来自外部检索）
        {context_contrast if context_contrast.strip() else "无相关内容"}

        请基于以上所有材料，完成量化对比分析。
        要求 ：全文为一段连贯文字，不使用项目符号。
        """


        # ⭐ math-enabled Agent 推理 + 工具执行
        res = llm_agent.invoke({"messages": [
            {"role": "user", "content": prompt}
        ]})

        answer = next(
            (m.content for m in reversed(res["messages"]) if isinstance(m, AIMessage)),
            ""
        ).strip()
        answer = strip_think_content(answer)

        print(f"\n📌 量化对比分析结果：\n{answer}")
        return answer


        # messages = [
        # {"role": "system", "content": system_msg},
        # {"role": "user", "content": prompt}
        # ]

        # chat_response = client.chat.completions.create(
        #     model=model,
        #     messages=messages,
        #     temperature=0.01,
        # )

        # answer = chat_response.choices[0].message.content.strip()
        # print(f"\n✅ 对比分析结果：\n{answer}")
        # return answer
    
    except Exception as e:
        print(f"❌ LLM 生成失败：{e}")
        return None
def quantitative_comparison_agent(query_chinese:str=None, query_english: str=None,title: str=None ) -> str:
    try:
        # -----source: 中文 -----
        
        if query_chinese:
            collected_snippets_chinese = compare_db(query_chinese, language="zh")

        # -----source: English -----
        if query_english:
            collected_snippets_english = compare_db(query_english, language="en", search_k=3)

        #2. 找到所有的doc后，根据query 来找最相关的片段
        
        searcher = SearchCollectedInfo(
            encoder = encoder,
            language="zh",
            collected_snippets=collected_snippets_chinese,
            search_top_k=5,
            file_path=f"/Users/wangyini/Desktop/code/compare/relavant/{query_chinese}/query_results_contrast_zh.json"   # 可选：提供就会自动落盘
        )
        results_Contrast_chinese = searcher.search(query_chinese)
        del searcher
        gc.collect()
        torch.mps.empty_cache()

        searcher = SearchCollectedInfo(
            encoder = encoder,
            language="en",
            collected_snippets=collected_snippets_english,
            search_top_k=5,
            file_path=f"/Users/wangyini/Desktop/code/compare/relavant/{query_chinese}/query_results_contrast_en.json"   # 可选：提供就会自动落盘
        )
        results_Contrast_english = searcher.search(query_english)
        del searcher
        gc.collect()
        torch.mps.empty_cache()

        contrast_text_chinese = join_result_snippets(results_Contrast_chinese)
        contrast_text_english = join_result_snippets(results_Contrast_english) 
        #contrast_text_english = ""
        contrast_text = contrast_text_chinese + "\n" + contrast_text_english

        snips_Original = collect_snippets_from_original(file_path=f"/Users/wangyini/Desktop/code/compare/original_db/{title}.txt", snippet_chunk_size=300)
        searcher = SearchCollectedInfo(
            encoder = encoder,
            language="zh",
            collected_snippets=snips_Original,
            search_top_k=2,
            file_path=f"/Users/wangyini/Desktop/code/compare/relavant/{query_chinese}/query_results_original.json"   # 可选：提供就会自动落盘
        )
        results_Original = searcher.search(query_chinese)
        original_text = join_result_snippets(results_Original)
        del searcher
        gc.collect()
        torch.mps.empty_cache()



        compare_result = quantitative_comparison_llm(
            context_original=original_text,
            context_contrast=contrast_text,
            query=query_chinese
        )
    except Exception as e:
        print(f"❌ 检索失败: {query_chinese} | error: {e}")
        return None
    return compare_result


def attitudinal_viewpoint_llm(context_original: str, context_contrast: str, query: str) -> str:
    try:
        # --- 角色定义 ---
        system_msg = (
            "你是一名高级政策语篇分析师，专长于识别和比较不同文本中隐含或显性的态度、立场与价值取向。"
            "你需要严格基于给定文本，判断作者或文本主体在特定议题上的态度差异，并以中立、学术的方式进行对比分析。"
        )

        # --- 用户任务 prompt ---
        prompt = f"""
        你将分析多段文本（可能来自主文档与外部材料），目标是针对“用户查询”中描述的议题，
        提取并比较其中的**态度、立场、情感倾向或价值判断**差异。

        请严格遵守以下分析规则：

        1. **任务导向分析**（对每个相关主体）：
            - **判断倾向**：明确是正面（支持/赞扬）、负面（反对/批评）还是中立（陈述/保留）；
            - **判断对象**：指出态度针对的具体对象；
            - **判断依据**：引用体现立场的关键词、原句或修辞策略。

        2. **多维对比分析**（在多个主体或文本间）：
            - **情感倾向差异**：比较支持、反对或保留态度的强度与表达方式；
            - **立场归属差异**：识别主体所属阵营；
            - **价值取向差异**：分析其论述基于何种价值观。
        3. **不依赖来源结构**：即使“原始上下文”为空，也应基于现有内容进行立场判断；
        4. **识别潜在对比**：若不同文本都提及同一主题（如“方案可行性”、“地区反应”），应揭示其语气和态度差；
        5. **保持中立**：你不是评论员，而是分析者。请避免主观推测，只陈述语义上可观察到的态度；
        6. **输出要求**：开头：直接回应查询；中间：分条列出不同文本的态度、倾向与依据；结尾：总结主要对比结论

        【用户查询】
        {query}

        【原始上下文】
        {context_original if context_original.strip() else "（空）"}

        【补充上下文】
        {context_contrast if context_contrast.strip() else "（空）"}
        """

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt}
        ]

        chat_response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.01,
        )

        answer = chat_response.choices[0].message.content.strip()
        answer = strip_think_content(answer)

        print(f"\n✅ 立场对比分析：\n{answer}")
        return answer

    except Exception as e:
        print(f"❌ LLM 生成失败：{e}")
        return None
def attitudinal_viewpoint_agent(query_chinese:str=None, query_english: str=None,title: str=None) -> str:
    try:
        # -----source: 中文 -----
        
        if query_chinese:
            collected_snippets_chinese = compare_db(query_chinese, language="zh")

        # -----source: English -----
        if query_english:
            collected_snippets_english = compare_db(query_english, language="en", search_k=3)

        #2. 找到所有的doc后，根据query 来找最相关的片段
        
        searcher = SearchCollectedInfo(
            encoder=encoder,
            language="zh",
            collected_snippets=collected_snippets_chinese,
            search_top_k=5,
            file_path=f"/Users/wangyini/Desktop/code/compare/relavant/{query_chinese}/query_results_contrast_zh.json"   # 可选：提供就会自动落盘
        )
        results_Contrast_chinese = searcher.search(query_chinese)
        del searcher
        gc.collect()
        torch.mps.empty_cache()

        searcher = SearchCollectedInfo(
            encoder=encoder,
            language="en",
            collected_snippets=collected_snippets_english,
            search_top_k=5,
            file_path=f"/Users/wangyini/Desktop/code/compare/relavant/{query_chinese}/query_results_contrast_en.json"   # 可选：提供就会自动落盘
        )
        results_Contrast_english = searcher.search(query_english)
        del searcher
        gc.collect()
        torch.mps.empty_cache()

        contrast_text_chinese = join_result_snippets(results_Contrast_chinese)
        contrast_text_english = join_result_snippets(results_Contrast_english) 
        #contrast_text_english = ""
        contrast_text = contrast_text_chinese + "\n" + contrast_text_english

        snips_Original = collect_snippets_from_original(file_path=f"/Users/wangyini/Desktop/code/compare/original_db/{title}.txt", snippet_chunk_size=300)
        searcher = SearchCollectedInfo(
            encoder=encoder,
            language="zh",
            collected_snippets=snips_Original,
            search_top_k=2,
            file_path=f"/Users/wangyini/Desktop/code/compare/relavant/{query_chinese}/query_results_original.json"   # 可选：提供就会自动落盘
        )
        results_Original = searcher.search(query_chinese)
        del searcher
        gc.collect()
        torch.mps.empty_cache()
        original_text = join_result_snippets(results_Original)



        compare_result = attitudinal_viewpoint_llm(
            context_original=original_text,
            context_contrast=contrast_text,
            query=query_chinese
        )
    except Exception as e:
        print(f"❌ 检索失败: {query_chinese} | error: {e}")
        return None
    return compare_result




def substantive_comparison_llm(context_original: str, context_contrast: str, query: str) -> str:
    try:
        # --- system message：角色设定 ---
        system_msg = (
            "你是一名国际政策分析专家，专长于多来源文本的政策内容对比研究。"
            "你的任务是从多个政策相关文本中，系统抽取、整合和比较它们在政策目标、执行机制、法律依据等方面的实质内容差异。"
            "请以逻辑清晰、专业客观的方式，输出结构化对比结论。"
        )

        # --- user prompt ---
        prompt = f"""
        你将严格分析以下文本内容（原始文本与补充材料料），
        目标是围绕“用户查询”所描述的议题，对比它们在**政策实质内容**上的异同。

        请严格遵守以下分析规则：

        1. **聚焦政策内容**：只分析政策的“做法、机制、目标、执行、法律框架”等具体内容；
        - 不关注情绪或立场（这些由立场智能体处理）；
        - 不关注数据和数量（这些由量化智能体处理）。
        2. **内容抽取层级**（从文本中系统提取并对比与政策内容相关的关键信息，包括但不限于：）：
        - 政策目标（Policy Objectives）
        - 实施机制（Implementation Mechanisms）
        - 执行主体（Responsible Actors）
        - 法律或制度依据（Legal/Institutional Basis）
        - 地理与时间范围（Scope & Timeline）
         **若文本中出现上述未列出但重要的实质性要素**，应主动识别并纳入对比；

        3. **结构化比较**：
        - 若两文本都包含上述要素，逐项对比；
        - 若仅一方包含，指出“另一方缺失此维度”；
        - 若出现相似表述但逻辑不同，应揭示隐含的政策导向差异。
        4. **兼容不完全文本**：若原文缺失，可仅基于对比材料完成分析；
        5. **输出格式要求**：开头：直接回应用户查询；中间：以项目符号列出各维度对比；结尾：总结政策设计逻辑的差异与可能影响。

        【用户查询】
        {query}

        【原始上下文】
        {context_original if context_original.strip() else "（空）"}

        【对比上下文】
        {context_contrast if context_contrast.strip() else "（空）"}
"""

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt}
        ]

        chat_response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.01,
        )

        answer = chat_response.choices[0].message.content.strip()
        answer = strip_think_content(answer)

        print(f"\n✅ 政策内容对比分析：\n{answer}")
        return answer

    except Exception as e:
        print(f"❌ LLM 生成失败：{e}")
        return None


def substantive_comparison_agent(query_chinese:str=None, query_english: str=None,title: str=None) -> str:
    try:
        # -----source: 中文 -----
        
        if query_chinese:
            collected_snippets_chinese = compare_db(query_chinese, language="zh")

        # -----source: English -----
        if query_english:
            collected_snippets_english = compare_db(query_english, language="en", search_k=3)

        #2. 找到所有的doc后，根据query 来找最相关的片段
        
        searcher = SearchCollectedInfo(
            encoder=encoder,
            language="zh",
            collected_snippets=collected_snippets_chinese,
            search_top_k=5,
            file_path=f"/Users/wangyini/Desktop/code/compare/relavant/{query_chinese}/query_results_contrast_zh.json"   # 可选：提供就会自动落盘
        )
        results_Contrast_chinese = searcher.search(query_chinese)
        del searcher
        gc.collect()
        torch.mps.empty_cache()

        searcher = SearchCollectedInfo(
            encoder=encoder,
            language="en",
            collected_snippets=collected_snippets_english,
            search_top_k=5,
            file_path=f"/Users/wangyini/Desktop/code/compare/relavant/{query_chinese}/query_results_contrast_en.json"   # 可选：提供就会自动落盘
        )
        results_Contrast_english = searcher.search(query_english)
        del searcher
        gc.collect()
        torch.mps.empty_cache()

        contrast_text_chinese = join_result_snippets(results_Contrast_chinese)
        contrast_text_english = join_result_snippets(results_Contrast_english) 
        #contrast_text_english = ""
        contrast_text = contrast_text_chinese + "\n" + contrast_text_english

        snips_Original = collect_snippets_from_original(file_path=f"/Users/wangyini/Desktop/code/compare/original_db/{title}.txt", snippet_chunk_size=300)
        searcher = SearchCollectedInfo(
            encoder=encoder,
            language="zh",
            collected_snippets=snips_Original,
            search_top_k=2,
            file_path=f"/Users/wangyini/Desktop/code/compare/relavant/{query_chinese}/query_results_original.json"   # 可选：提供就会自动落盘
        )
        results_Original = searcher.search(query_chinese)

        original_text = join_result_snippets(results_Original)
        del searcher
        gc.collect()
        torch.mps.empty_cache()

        compare_result = substantive_comparison_llm(
            context_original=original_text,
            context_contrast=contrast_text,
            query=query_chinese
        )
    except Exception as e:
        print(f"❌ 检索失败: {query_chinese} | error: {e}")
        return None
    return compare_result


def compare_conclusion_llm(main_question: str, dim_mapping:dict, media_conclusions: list) -> str:
    """
    结论智能体：
    输入：整个 main_question 下的多维度（compare_question）及对应的子问题分析结果。
    输出：针对所有维度的综合性结论总结。
    """
    try:
        # --- system message：角色设定 ---
        # system_msg = (
        #     "你是一名资深政策分析师，擅长整合多源专业分析，生成结构清晰、逻辑严谨、洞察深刻的综合对比报告。"
        #     "你将收到一组针对同一对比问题的子问题及其对应的分析结论，每个结论来自不同类型的专家智能体（量化、立场、政策内容）。"
        #     "你的任务是融合这些证据，形成一份连贯、有层次、有结论的综合分析。"
        # )
        system_msg = (
            "你是一名具有深厚国际政策分析经验的智库研究员，"
            "擅长将多维度的对比分析结果整合为逻辑严谨、层次清晰的报告。"
            "你的文字风格应正式、学术、凝练。"
        )


        # --- 拼接“对比维度 -> 子问题与结论”结构 ---
        dimension_blocks = []
        for dim_idx, dim_item in enumerate(media_conclusions, start=1):
            compare_question = dim_item.get("compare_question", "")
            compare_dimension = dim_mapping.get(compare_question, "未定义维度")
            # 这边用dimesion map 可以吗
            sub_results = dim_item.get("sub_results", [])

            sub_items = []
            for sub_idx, sub_item in enumerate(sub_results, start=1):
                sub_query = sub_item["sub_query"]["chinese_query"]
                analysis_result = sub_item.get("analysis_result", "").strip()
                sub_items.append(f"  {sub_idx}. 子问题：{sub_query}\n     对比结论：{analysis_result}\n")

            sub_text = "\n".join(sub_items)
            block = f"对比维度 {dim_idx}：{compare_dimension}-对比问题{compare_question}\n{sub_text}\n"
            dimension_blocks.append(block)

        all_dimensions_text = "\n".join(dimension_blocks)

       
        # --- user prompt ---
        prompt = f"""
        主问题：{main_question}

        以下是该主问题下的多个对比维度及其推理链结果：

        {all_dimensions_text}

        请你综合以上内容，从总体上撰写一段正式的研究结论。
        要求：
        1. 阅读并综合各维度下的对比结论；
        2. 提炼主要发现、差异点与趋势；
        3. 用正式中文撰写一段综合性结论，逻辑清晰、条理分明；
        4. 先总体概括研究问题的主要对比结果；
        5. 再逐维度总结各维度的对比结论；
        6. 最后给出宏观判断或综合洞见，指出不同维度之间的逻辑关系或趋势；
        7. 不要复述子问题或编号，直接输出连贯自然的段落。

        输出格式示例：
        【总体结论】
        （正式中文，总结每个维度的关键差异、共性与推论。）
                """

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt}
        ]

        chat_response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.1,
        )

        answer = chat_response.choices[0].message.content.strip()
        answer = strip_think_content(answer)

        print(f"\n✅ 结论生成成功：\n{answer}")
        return answer

    except Exception as e:
        print(f"❌ LLM 生成失败：{e}")
        return None


def compare_dimension_summary_llm(main_question: str, dimension: str, compare_question: str, sub_results: list) -> str:
    """
    单维度结论智能体：
    输入：一个维度下的 compare_question 及其所有子问题的分析结论
    输出：对该维度下所有分析结果的总结陈述
    """
    try:
        system_msg = (
             "你是一名具有深厚国际政策分析经验的智库研究员，"
            "擅长将某一具体维度下的所有子问题的对比分析结果整合为逻辑严谨、层次清晰的报告。"
            "你的文字风格应正式、学术、凝练。严格避免复述提示词。"
        )
        
        # 构造子问题结果文本
        sub_items = []
        for sub_idx, sub_item in enumerate(sub_results, start=1):
            sub_query = sub_item["sub_query"]["chinese_query"]
            raw_result = sub_item.get("analysis_result")
            analysis_result = raw_result.strip() if isinstance(raw_result, str) else None
            if not analysis_result:  # 空就跳过
                print(f"⚠️ 空结果跳过：{sub_query}")
                continue


            # analysis_result = sub_item.get("analysis_result", "").strip()
            sub_items.append(f"  {sub_idx}. 子问题：{sub_query}\n     对比结论：{analysis_result}\n")
            
        sub_text = "\n".join(sub_items)

        prompt = f"""
        主问题：{main_question}
        该主问题下的某一对比维度：{dimension}
        该对比维度对应的对比问题：{compare_question}

        以下是该维度下多个子问题的对比分析结果：

{sub_text}

        请你阅读并综合这些对比分析结论，形成对该维度的综合性总结。
        要求：
        1. 输出为连续一段正式中文，不要使用编号
        2. 提炼维度核心差异、主要趋势与关键关系
        3. 避免重复子问题内容，聚焦逻辑总结与洞见
        4. 给出明确推断或趋势判断，而非简单陈述
        """

        

        messages = [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": prompt}
        ]

        chat_response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.1,
        )

        answer = chat_response.choices[0].message.content.strip()
        
        answer = strip_think_content(answer)

        print(f"\n🎯 维度综合成功：[{dimension}]\n{answer}")
        return answer

    except Exception as e:
        print(f"❌ 维度总结生成失败 ({dimension})：{e}")
        return ""











#quantitative_comparison_agent(query_chinese="2024年美国在中东的经济援助总额与2023年相比有何变化？", query_english="US economic aid to the Middle East 2024 vs 2023 after \"Trump Gaza proposal\"")
#quantitative_comparison_agent(query_chinese="特朗普政府与奥巴马政府在加沙地区的经济援助金额有何变化？",query_english="\"Trump administration\" vs \"Obama administration\" economic aid \"Gaza region\"")
#attitudinal_viewpoint_agent(query_chinese="沙特阿拉伯对“特朗普加沙计划”的官方立场是什么？",query_english="\"Saudi Arabia government\" official stance \"Trump Gaza plan\"")
#"2024年美国在中东的经济援助总额与2023年相比有何变化？"
#substantive_comparison_agent(query_chinese="“特朗普加沙治理方案”与奥巴马政府中东政策在区域影响力上的差异是什么？",query_english="\"Trump Gaza governance proposal\" vs \"Obama Middle East policy\" regional influence")
"""

db_path = "/Users/wangyini/Desktop/code/compare/search_results_db/特朗普为何提出加沙治理方案/search_data.json"
subq = "特朗普方案是否主要基于对巴勒斯坦利益的忽视，以实现以色列的战略利益最大化？"
query = "特朗普方案实施前后的巴勒斯坦经济状况对比"

# 只要前 K 段最相关片段
snips_Contrast = collect_snippets_from_db(db_path, subq)
# collected_snippets 由你上游的 collect_snippets_from_db 返回
searcher = SearchCollectedInfo(
    collected_snippets=snips_Contrast,
    search_top_k=5,
    file_path="/Users/wangyini/Desktop/code/compare/tmp/query_results.json"   # 可选：提供就会自动落盘
)
results_Contrast = searcher.search(query)
contrast_text = join_result_snippets(results_Contrast)

 
snips_Original = collect_snippets_from_original(file_path="/Users/wangyini/Desktop/code/compare/original_db/1.txt", snippet_chunk_size=500)
searcher = SearchCollectedInfo(
    collected_snippets=snips_Original,
    search_top_k=2,
    file_path="/Users/wangyini/Desktop/code/compare/tmp/query_results_original.json"   # 可选：提供就会自动落盘
)

results_Original = searcher.search(query)
original_text = join_result_snippets(results_Original)
print("original_text",original_text)
print("##################################")
print("contrast_text",contrast_text)
res1 = textual_numerical_llm(
        context_original=original_text,
        context_contrast=contrast_text,
        query=query
    )
print(res1) 

"""
