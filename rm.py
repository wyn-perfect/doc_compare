TAVILY_API_KEY = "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" 
OPENAI_API_KEY="sk-G3PsDts9TMYJG3Qqz4AUdZ7ggde0hrWAeTbZUBMqcEH3vQIq"
OPENAI_APTI_KEY_3 = "sk-jHpJxWTEhpszNgWkP6y47ebIw1NKHjnZ4ABgoE6Z9z3XcPxh"
import random
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader
import tempfile
import re
import os
import json
import time
from typing import Union, List,Callable,Dict
import threading
import httpx
import concurrent.futures
from trafilatura import extract
from tavily import TavilyClient
import chardet
from urllib.parse import urlparse, urlunparse
from playwright.sync_api import sync_playwright

BROWSER_HEADERS = {
            "User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/127.0.0.0 Safari/537.36"),
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.9,zh-CN;q=0.8,zh;q=0.7",
            "Accept-Encoding": "gzip, deflate, br",
            "Connection": "keep-alive",
            # 这些并非必须，但有些 WAF 会看：
            "Upgrade-Insecure-Requests": "1",
            "Sec-Fetch-Dest": "document",
            "Sec-Fetch-Mode": "navigate",
            "Sec-Fetch-Site": "none",
            "Sec-Fetch-User": "?1",
        }


#------------------------处理pdf和html函数
def is_pdf_response(content: bytes, headers: dict) -> bool:
        """双保险：通过 Content-Type 和 文件头判断是否为 PDF。"""
        content_type = headers.get("Content-Type", "").lower()
        if "application/pdf" in content_type:
            return True
        clean_head = content[:20].lstrip(b"\xef\xbb\xbf").strip()
        return b"%PDF" in clean_head
    
def extract_pdf_text_from_url(url: str) -> str:
    """用 PyPDFLoader 解析 PDF 链接内容"""
    try:
        with httpx.Client(follow_redirects=True, timeout=30.0) as client:
            res = client.get(url)
            res.raise_for_status()

        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(res.content)
            tmp_path = tmp.name

        loader = PyPDFLoader(tmp_path)
        docs = loader.load()
        os.remove(tmp_path)
        raw_text = "\n".join([d.page_content for d in docs]).strip()
        cleaned_lines = []
        for line in raw_text.splitlines():
            line = line.strip()
            if len(line) > 20:  # 行太短的丢掉
                cleaned_lines.append(line)
        text = "\n".join(cleaned_lines)
        return text.strip()

    except Exception as e:
        print(f"⚠️ PDF 解析失败: {url} - {e}")
        return None

def extract_html_text(content: bytes) -> str:
    """安全地提取 HTML 正文文本"""
    if isinstance(content, bytes):
        # 自动探测编码
        encoding = chardet.detect(content)["encoding"] or "utf-8"
        content = content.decode(encoding, errors="ignore")
    article_text = extract(
        content,
        include_tables=False,
        include_comments=False,
        output_format="txt",
        favor_recall=True,
        no_fallback=False,
    )
    if article_text and article_text.strip():
        return article_text.strip()
    return None

def download_with_playwright(url: str):
    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                user_agent=BROWSER_HEADERS["User-Agent"],
                locale="en-US",
            )
            page = context.new_page()
            page.goto(url, wait_until="networkidle", timeout=30000)
            html = page.content()
            browser.close()
            return html.encode("utf-8")
    except Exception as e:
        print(f"Playwright error for {url}: {e}")
        return None

def strip_urls(text: str) -> str:
    """
    去掉各种链接形式：
    - 裸链: http(s)://... 或 www....
    - 括号包裹: (https://...)
    - Markdown: [可见文本](https://...)
    """
    if not text:  # ✅ 如果是 None 或 空字符串，直接返回空串
        return ""
    # 先把 Markdown 链接替换成锚文本
    text = re.sub(r'\[([^\]]+)\]\((?:https?://|www\.)[^\s)]+\)', r'\1', text)
    # 去掉括号包裹或裸露的 http(s) 链接
    text = re.sub(r'\(?https?://[^\s)]+\)?', '', text)
    # 去掉 www. 开头的裸链
    text = re.sub(r'\bwww\.[^\s)]+', '', text)
    # 清理因去链留下的成对空括号或多余空格
    text = re.sub(r'\(\s*\)', '', text)
    text = re.sub(r'\s{2,}', ' ', text)
    # 4. 删除邮箱地址
    text = re.sub(r'[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}', '', text)
    # 去掉 [title](url)
    text = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', text)
    # 去掉图片 ![alt](url)
    text = re.sub(r'!\[([^\]]*)\]\([^)]+\)', r'\1', text)

    return text.strip()

def smart_split(text, max_size=500, separators=None):
        #print(type(text), text[:200] if isinstance(text, str) else text)
        if separators is None:
            separators=[
                "\n\n",
                "\n",
                ".",
                "\uff0e",  # Fullwidth full stop 全角英文句号
                "\u3002",  # Ideographic full stop 中文句号
                #",",
                "\uff0c",  # Fullwidth comma 全角英文逗号
                "\u3001",  # Ideographic comma 中文顿号
                " ",
                "\u200B",  # Zero-width space
                "",
            ]
        chunks = []
        current_chunk = ""

        for sep in separators:
            if sep in text:
                parts = text.split(sep)
                for part in parts:
                    if not part.strip():
                        continue
                    if len(current_chunk) + len(part) + len(sep) <= max_size:
                        current_chunk += part + sep
                    else:
                        if current_chunk.strip():
                            chunks.append(current_chunk.strip())
                        current_chunk = part
                break

        if current_chunk.strip():
            chunks.append(current_chunk.strip())

        # 没有任何分隔符的兜底切
        if len(chunks) == 0 and len(text) > max_size:
            for i in range(0, len(text), max_size):
                chunks.append(text[i:i+max_size])

        return chunks


def clean_and_reconstruct_snippets(snippets, min_line_length=20,language="zh"):
    """
    清理和重构文本片段列表。
    
    参数:
        snippets (list): 文本片段列表，每个片段的字符数不超过100。
        min_line_length (int): 保留的行的最小字符数，默认为10。
    
    返回:
        list: 清理和重构后的文本片段列表。
    """
    if not snippets:
        return []
    cleaned_snippets = []
    
    for snippet in snippets:
        if not snippet:
            continue
        snippet = snippet.strip()
        if not snippet:
            continue
        # 使用正则表达式分割文本，支持多个换行符、空格或多个空格
        if language == "zh":
            lines = re.split(r'\s+', snippet)  # '\s+' 匹配一个或多个空白字符（包括空格、换行符等）
        
            # 过滤掉字数过少的行和无关文本
            filtered_lines = []
            for line in lines:
                # 去掉首尾空格
                line = line.strip()
                # 如果行的长度大于 min_line_length，则保留
                if len(line) >= min_line_length :
                    filtered_lines.append(line)
            
            # 将保留下来的行重新拼凑成一个新的片段
            if filtered_lines:
                cleaned_snippet = "\n".join(filtered_lines)
                cleaned_snippets.append(cleaned_snippet)
        else:
            # —— 英文处理：只去掉 URL，保留原始内容 ——
            #snippet = strip_urls(snippet)
            if snippet:
                cleaned_snippets.append(snippet)

            # lines = re.split(r'(?:\r?\n+|\s{3,})', snippet)  # 支持多个换行符或多个空格
            # filtered_lines = []
            # for line in lines:
            #     line = line.strip()
            #     if not line:
            #         continue
            #     # 去掉各类链接
            #     line = strip_urls(line)
            #     if not line:
            #         continue
            #     # 以“非空白字符数”作为长度阈值，避免空格影响判断
            #     non_ws_len = len(re.sub(r'\s+', '', line))
            #     if non_ws_len >= min_line_length:
            #         filtered_lines.append(line)

            # if filtered_lines:
            #     cleaned_snippets.append("\n".join(filtered_lines)) 
    return cleaned_snippets


def save_results_to_json(
    results,
    json_dir: str = "/Users/wangyini/Desktop/code/compare/search_results_db",  # 改为目录路径
    json_sec_dir: str = None,  # 独立定义文件名
    json_file: str = "search_data.json"  # 独立定义文件名
):
    """
    将搜索结果保存到全局文件库的 JSON 中（每次重新创建新的文件）

    Args:
        results: 搜索结果列表，结构同 TavilySearchRM 输出
        json_dir: 全局文件库目录路径 (默认：STORM项目专用数据目录)
        json_file: JSON 文件名 (默认：search_data.json)
    """
    # 构建完整路径
    if json_sec_dir:
        json_path = os.path.join(json_dir, json_sec_dir, json_file)
    
    else:
        json_path = os.path.join(json_dir, json_file)
    
    try:
        # 创建多级目录 (exist_ok=True 自动处理已存在场景)
        os.makedirs(json_dir, exist_ok=True)

        # 直接将新的结果写入 JSON 文件，覆盖旧文件
        with open(json_path, 'w', encoding='utf-8-sig') as f:
            json.dump(
                results,  # 直接写入新的搜索结果
                f,
                ensure_ascii=False,
                indent=2,  # 更紧凑的缩进
                separators=(',', ':')  # 移除多余空格
            )

        print(f"成功更新：已写入 {len(results)} 条搜索结果")

    except Exception as e:
        print(f"操作失败：{str(e)}")
        # 可添加错误上报逻辑







# 自定义网页处理
class WebPageHelper:
    """Helper class to process web pages.

    Acknowledgement: Part of the code is adapted from https://github.com/stanford-oval/WikiChat project.
    """

    def __init__(
        self,
        min_char_count: int = 150, #考虑的文本字符不能低于150  
        snippet_chunk_size: int = 500, 
        max_thread_num: int = 1,
    ):
        """
        Args:
            min_char_count: Minimum character count for the article to be considered valid.
            snippet_chunk_size: Maximum character count for each snippet.
            max_thread_num: Maximum number of threads to use for concurrent requests (e.g., downloading webpages).
        """
        
        self.httpx_client = httpx.Client(
            headers=BROWSER_HEADERS,
            follow_redirects=True,
            http2=True,                 # 让握手更接近浏览器
            verify=True,                # 别关校验
            timeout=httpx.Timeout(20.0, connect=10.0),
            limits=httpx.Limits(max_connections=4, max_keepalive_connections=2),
        )
        self.min_char_count = min_char_count
        self.max_thread_num = max_thread_num
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=snippet_chunk_size,
            chunk_overlap=20,
            length_function=len,
            is_separator_regex=False,
            separators=[
                "\n\n",
                "\n",
                #".",
                "\uff0e",  # Fullwidth full stop
                "\u3002",  # Ideographic full stop
                #",",
                "\uff0c",  # Fullwidth comma
                "\u3001",  # Ideographic comma
                " ",
                "\u200B",  # Zero-width space
                "",
            ],
        )

    def _seed_cookies(self, url: str):
        """部分站点先访问根域名发 Cookie，再访问文章页更像浏览器。"""
        pr = urlparse(url)
        root = urlunparse((pr.scheme, pr.netloc, "/", "", "", ""))
        try:
            self.httpx_client.get(root)
        except httpx.HTTPError:
            pass
    
    def download_webpage(self, url: str):
        url = url.strip()
        # 随机微停，降低爬虫特征
        time.sleep(random.uniform(0.3, 0.9))

        try:
            # self._seed_cookies(url)
            #res = self.httpx_client.get(url, timeout=4)
            res = self.httpx_client.get(url)
            if res.status_code >= 400:
                res.raise_for_status()
            print(f"✅ 成功下载网页: {url} (长度: {len(res.content)} 字节)")
            # PDF 检测
            if is_pdf_response(res.content, res.headers):
                print(f"📄 检测到 PDF: {url}")
                return {"type": "pdf", "content": res.content}

            print(f"✅ 成功下载 HTML 网页: {url}")
            return {"type": "html", "content": res.content}
        
            #return res.content
        except httpx.HTTPStatusError as exc:
            code = exc.response.status_code
            print(f"HTTP {code} for {url}")
            if code in (403, 429, 503):
                # —— 需要浏览器兜底 ——
                html = download_with_playwright(url)
                if html:
                    return {"type": "html", "content": html}
            return None
        # ⛔ 连接错误（比如 SSL/TLS 失败、网络不通）
        except httpx.ConnectError as exc:
            print(f"❌ 连接错误: {url} - {str(exc)}")
            return None

        # ⛔ 读取超时
        except httpx.ReadTimeout as exc:
            print(f"⏳ 请求超时: {url} - {str(exc)}")
            return None

        # ⛔ 其他未知异常
        except Exception as exc:
            print(f"❌ 未知错误: {url} - {repr(exc)}")
            return None
            #print(f"--- Error while requesting {exc.request.url!r} - {exc!r}")
            #return None
    # 输入为 URL 列表，返回一个字典，键为 URL，值为该 URL 对应的文章文本内容（text）
    def urls_to_articles(self, urls: List[str]) -> Dict:
        """
        输入的是:url列表
        输出的是字典：
        {
            "http://example.com/article1": {
                "text": "这里是文章1的正文内容，长度超过150个字符。文章详细介绍了某个主题，包含多个段落和有用的信息。"
            },
            "http://example.com/article2": {
                "text": "这里是文章2的正文内容，同样长度超过150个字符。这篇文章探讨了另一个有趣的话题，并提供了丰富的细节。"
        }
}
        """
        # 线程池并行下载 (加速请求)
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=self.max_thread_num
        ) as executor:
            raw_results = list(executor.map(self.download_webpage, urls))
        
        articles = {}
        # 解析HTML正文内容
        # for h, u in zip(htmls, urls):
        #     if h is None:
        #         continue
            
        #     article_text = extract(
        #         h,
        #         include_tables=False,
        #         include_comments=False,
        #         output_format="txt",
                
        #     )
            # # 过滤短文本
            # if article_text is not None and len(article_text) > self.min_char_count:
            #     articles[u] = {"text": article_text}
        for raw, u in zip(raw_results, urls):
            if raw is None:
                continue
            if raw["type"] == "pdf":
                text = extract_pdf_text_from_url(u)
                
            else:
                text = extract_html_text(raw["content"])
            
            if text:
                text = strip_urls(text)
            else:
                print(f"⚠️ 未提取到正文（提取函数返回None）: {u}")
                continue   

            if text and len(text) > self.min_char_count:
                articles[u] = {"text": text}
            else:
                print(f"⚠️ 未提取到有效正文: {u}")
                
        


        return articles
    # 就是把原文处理成片段 方便后面的嵌入表示
    # 输入为 URL 列表，返回一个字典，键为 URL，值为该 URL 对应的网页片段列表（snippets）
    def urls_to_snippets(
        self,
        urls: List[str] = None,
        articles: Dict = None,   # ✅ 新增参数
        language: str = "zh"
    ) -> Dict:
        """
        输出：
        {
            "http://example.com/article1": {
                "text": "这里是文章1的正文内容...",
                "snippets": ["片段1内容", "片段2内容", ...]
            },
            "http://example.com/article2": {
                "text": "这里是文章2的正文内容...",
                "snippets": ["片段1内容", "片段2内容", ...]
            }
        }
        """
        # articles = self.urls_to_articles(urls)
        for u in articles:
            articles[u]["snippets"] = self.text_splitter.split_text(articles[u]["text"]) # 增加一个字段的内容
            articles[u]["snippets"] = clean_and_reconstruct_snippets(articles[u]["snippets"])
        
        return articles








class TavilySearchRM():
    """Retrieve information from custom queries using Tavily."""
   
    # 构造函数 初始化
    def __init__(
        self,
        tavily_search_api_key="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",
        backup_api_key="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",
        k: int = 2, # 检索返回的前topk的文章
        min_char_count: int = 100, #每个块的最小字符数（默认为 150）。
        snippet_chunk_size: int = 500, #将检索到的内容分割成块时，每个块的大小（默认为 250）不得超过的最大数。
        webpage_helper_max_threads=1,
        is_valid_source: Callable = None,
        include_raw_content=False, # 每个网页的原始内容（清洗和解析后的 HTML 内容）可以不用这个 这个出来之后仍然需要解析
        max_retries: int = 3,  # Maximum number of retries
        retry_delay: int = 5   # Delay between retries (in seconds)
    ):
        #super().__init__(k=k)
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=snippet_chunk_size,
            chunk_overlap=50,
            length_function=len,
            is_separator_regex=False,
            separators=[
                "\n\n",
                "\n",
                ".",
                "\uff0e",  # Fullwidth full stop 全角英文句号
                "\u3002",  # Ideographic full stop 中文句号
                ",",
                "\uff0c",  # Fullwidth comma 全角英文逗号
                "\u3001",  # Ideographic commm 全角中文顿号
                " ",
                "\u200B",  # Zero-width space
                "",
            ],
        )

        self.tavily_search_api_key = tavily_search_api_key
        self.backup_api_key = backup_api_key
        self.k = k
        self.webpage_helper = WebPageHelper(
            min_char_count=min_char_count,
            snippet_chunk_size=snippet_chunk_size,
            max_thread_num=webpage_helper_max_threads,
        )

        self.usage = 0
        self.max_retries = max_retries  # Maximum retries count
        self.retry_delay = retry_delay  # Delay between retries

        # Creates client instance that will use search. Full search params are here:
        self.tavily_client = TavilyClient(api_key=self.tavily_search_api_key)
        self.include_raw_content = include_raw_content  

        if is_valid_source:
            self.is_valid_source = is_valid_source
        else:
            self.is_valid_source = lambda x: True
    
    

    def get_usage_and_reset(self):
        usage = self.usage
        self.usage = 0
        return {"TavilySearchRM": usage}

    def forward(
        self, query_or_queries: Union[str, List[str]], exclude_urls: List[str] = [],language="zh"
    ):
       
        queries = (
            [query_or_queries]
            if isinstance(query_or_queries, str)
            else query_or_queries
        )
        self.usage += len(queries)

        collected_results = []
    
        for query in queries:
            args = {
                "query": query,          # 明确要求查询参数
                "max_results": self.k,   # ⭐️ 确保参数名称与API要求准确对应
                "include_raw_content": self.include_raw_content,
                "topic": "general",  # 主题可以是 "general" 或 "news"，根据需要调整
                "search_depth": "advanced",  # 搜索深度可以是 "basic"
                "chunks_per_source": 3  # 每个源的块数 [只有advance的时候才使用 每个来源会返回3个片段内容 每个片段内容的长度不会超过500个字符]
            }

            retries = 0
            while retries < self.max_retries:
                try:
                    # 尝试请求 API
                    # 返回关于这个query 的搜索结果
                    responseData = self.tavily_client.search(**args)
                    results = responseData.get("results",[]) # 返回的results 是一个搜索返回的结果列表 具体可以参考链接：https://docs.tavily.com/sdk/python/reference#response-format
                   
                    if not results:
                        print(f"No results found for query: {query}")
                        break  
                    
                    
                    print(len(results))
                    # Filter URLs with a score greater than 0.5. Alternatively, you can use a re-ranking model or an LLM to identify the most relevant sources, or cluster your documents and extract content only from the most relevant cluster
                    relevant_urls = []
                    for result in results:
                            if result.get('score', 0) > 0.2:
                                print("url:", result.get('url'))
                                relevant_urls.append(result.get('url'))

                    # 将这些分数超过0.5的链接传递给网页处理器
                    print(len(relevant_urls))

                    webpage_articles = self.webpage_helper.urls_to_articles(relevant_urls)
                    #webpage_snippets = self.webpage_helper.urls_to_snippets(relevant_urls)
                    webpage_snippets = {}
                    for u, obj in webpage_articles.items():
                        try:
                            if not obj or obj.get("text") is None:
                                print(f"⚠️ 无法提取正文: {u}")
                                continue
                            snips = self.webpage_helper.text_splitter.split_text(obj["text"])
                            #snips = smart_split(obj["text"])
                            #snips = smart_split(obj["text"])
                            webpage_snippets[u] = {"snippets": clean_and_reconstruct_snippets(snips,language=language)}
                        except Exception as e:
                            print(f"❌ 处理 {u} 时出错: {e}")
                            continue
                        # 保存到本地文件 方便调试 （webpage_articles 和 webpage_snippets）
                    #path = "/Users/wangyini/Desktop/code/compare/webpage_snippets_db"
                    tmp= {}
                    tmp["webpage_articles"] = webpage_articles
                    tmp["webpage_snippets"] = webpage_snippets
                    #save_results_to_json(tmp,json_dir=path)   

                    # 因为有些url 拿去给web处理 可能会失败所以这边需要再验证一下
                    for d in results:
                        if not isinstance(d, dict):
                            print(f"Invalid result: {d}\n")
                            continue
                        try:
                            # ensure keys are present
                            url = d.get("url", None)
                            title = d.get("title", None)
                            description = d.get("content", None)
                            snippets = []
                            # ✅ 标记是否使用 raw_content
                            has_raw_content = False
                            raw_text = d.get("raw_content")

                            if not url or not title or not description:
                                print(f"Skip incomplete result (missing url/title/description): {d}\n")
                                continue


                            if d.get("raw_content"):#The cleaned and parsed HTML content of the search result. 
                                print("正在处理 raw_content")
                                has_raw_content = True
                                snippets = self.text_splitter.split_text(d.get("raw_content"))
                                # 清理一下snippets
                                snippets = clean_and_reconstruct_snippets(snippets,language=language)

                            else:
                                snippets = self.text_splitter.split_text(d.get("content"))#这个可以不用这样处理 因为content 本来就很短
                                #snippets = [description]
                                #snippets.append(d.get("content"))
                                snippets = clean_and_reconstruct_snippets(snippets,language=language)

                            if not snippets:# 如果snipp因为clean之后变成空 那就把snip先
                                snippets = [description]

                            # ✅ 判断是否成功抓取网页正文
                            if url in webpage_articles:
                                webpage_article = webpage_articles[url].get("text", "")
                                webpage_snippets_list = webpage_snippets[url].get("snippets", [])
                                has_web_content = True if webpage_article else False

                                if not webpage_snippets_list:
                                    webpage_snippets_list = [description]
                            else:
                                webpage_article = description
                                webpage_snippets_list = snippets
                                has_web_content = False

                                  
                            if self.is_valid_source(url) and url not in exclude_urls:
                                result = {
                                    "query":query,
                                    "url": url,
                                    "title": title,
                                    "description": description,
                                    "snippets": snippets,
                                    "webpage_article": webpage_article,
                                    "webpage_snippets": webpage_snippets_list,
                                    "has_raw_content": has_raw_content,
                                    "has_web_content": has_web_content

                                }
                                collected_results.append(result)

                        except Exception as e:
                            
                            print(f"Error occurs when processing result: {e}\n")
                            print(f"Error occurs when searching query: {query}")
                    
                    break  # 如果成功获取结果，跳出重试循环
                except Exception as e:
                    print(f"Error occurred, attempt {retries}/{self.max_retries}: {e}")
                    import traceback
                    traceback.print_exc()
                    retries += 1
                    print(f"Error occurred, attempt {retries}/{self.max_retries}: {e}")
                    if retries < self.max_retries:
                        print(f"Retrying in {self.retry_delay} seconds...")
                        self.tavily_search_api_key = self.backup_api_key
                        time.sleep(self.retry_delay)  # 等待一段时间后重试
                    else:
                        
                        print(f"Max retries reached. Skipping this query: {query}")
                        break  # 跳出当前查询循环，避免无限重试
        
        #path = "/Users/wangyini/Desktop/code/compare/search_results_db"
        #save_results_to_json(collected_results,json_dir=path)  # 保存结果到指定路径的 JSON 文件
        
       
        # 打印统计信息
       
        return collected_results











# # Initialize search engines
# tavily_search = TavilySearchRM(k=5,tavily_search_api_key= TAVILY_API_KEY)
# searched_results = tavily_search.forward("为什么特朗普提出加沙治理方案")

# helper = WebPageHelper()
# articles = helper.urls_to_articles([
#     #"https://www.bbc.com/news/articles/c70155nked7o"
#     "https://www.brookings.edu/articles/what-could-the-israel-gaza-deal-mean-for-the-middle-east/"
# ])
# print(articles)
# #https://www.brookings.edu/articles/what-could-the-israel-gaza-deal-mean-for-the-middle-east/

# searcher = TavilySearchRM(
#     tavily_search_api_key=TAVILY_API_KEY,
#     k=5,
#     snippet_chunk_size=300,
# )

# results = searcher.forward("US economic aid to the Middle East 2024 vs 2023 after \"Trump Gaza proposal\"", language="en")


# helper = WebPageHelper()

# urls = [
#     #"https://arxiv.org/pdf/1706.03762.pdf"
#     "https://www.siis.org.cn/updates/cms/cms/202501/16173223riqz.pdf"
    
# ]

# #articles = helper.urls_to_snippets(urls)
# articles = helper.urls_to_articles(urls)

# for u, data in articles.items():
#     print("URL:", u)
#     print("正文长度:", len(data["text"]))
#     # print("片段数:", len(data["snippets"]))
#     # print("第一段:", data["snippets"], "...")
#     print(data["text"][:100])
