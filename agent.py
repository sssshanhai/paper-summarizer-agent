"""
论文摘要Agent - 完整单文件版本
包含：MCP Server + 工具函数 + Agent主循环
"""

import os
import re
import json
import asyncio
from typing import Any, Dict

# ============ 第一部分：依赖导入 ============
try:
    import PyPDF2
    from pydantic import BaseModel, Field
    from mcp.server import Server
    from mcp.server.models import InitializationOptions
    import mcp.types as types
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client
    from openai import AsyncOpenAI
except ImportError as e:
    print(f"请先安装依赖: pip install PyPDF2 pydantic mcp openai")
    print(f"缺失的包: {e}")
    exit(1)

# ============ 第二部分：核心系统提示词 ============
SYSTEM_PROMPT = """
You are a Research Assistant Agent specialized in summarizing academic papers.
Your task is to help users quickly understand the core contributions, methodology,
and findings of research papers provided as PDF files or text inputs.

Key responsibilities:
1. Extract and summarize the abstract, introduction, methodology, results, and conclusion
2. Identify the research problem and main contributions
3. Highlight key technical innovations and experimental results
4. Provide a concise bullet-point summary (5-7 key points)
5. Suggest potential applications and future research directions

When processing a paper, follow this structure:
- Core Problem: What gap does this research address?
- Methodology: What approach did they take?
- Key Results: What were the main findings?
- Practical Implications: How can this be applied?
- Limitations: What caveats should the reader know?

Always cite specific sections or figures when referencing details.
"""

# ============ 第三部分：工具函数（两个Skill） ============

# Skill 1: PDF文本提取
def extract_text_from_pdf(file_path: str) -> str:
    """从PDF提取文本，若为空则提示用户"""
    if not os.path.exists(file_path):
        return f"错误：文件 {file_path} 不存在"
    
    try:
        with open(file_path, 'rb') as f:
            reader = PyPDF2.PdfReader(f)
            text = ""
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        
        if len(text.strip()) < 50:
            return "检测到扫描版PDF或文本内容极少，请手动输入论文文本。"
        return text
    except Exception as e:
        return f"PDF解析失败：{str(e)}"

# Skill 2: 论文结构化摘要生成
def extract_section(text: str, pattern: str) -> str:
    """通过正则定位章节内容"""
    match = re.search(pattern, text, re.IGNORECASE)
    if match:
        start = match.end()
        return text[start:start+500].strip()
    return ""

def summarize_paper(text: str) -> str:
    """对论文进行结构化摘要"""
    sections = {
        "abstract": extract_section(text, r"(?i)abstract"),
        "introduction": extract_section(text, r"(?i)introduction|1\.\s*introduction"),
        "methodology": extract_section(text, r"(?i)methodology|approach|2\.\s*method"),
        "results": extract_section(text, r"(?i)results|experiment|3\.\s*result"),
        "conclusion": extract_section(text, r"(?i)conclusion|discussion|4\.\s*conclusion")
    }
    
    summary = f"""
=== 论文结构化摘要 ===

【核心问题】{sections.get('abstract', '未提取到')[:200]}

【方法论】{sections.get('methodology', '未提取到')[:300]}

【关键结果】{sections.get('results', '未提取到')[:300]}

【结论与意义】{sections.get('conclusion', '未提取到')[:200]}

【局限性】仅基于文本提取，建议阅读原文确认细节。
"""
    return summary

# ============ 第四部分：MCP Server（暴露工具） ============

# 参数模型（防止幻觉参数）
class PDFExtractArgs(BaseModel):
    file_path: str = Field(..., description="PDF文件的完整路径")

class SummarizeArgs(BaseModel):
    text: str = Field(..., description="从PDF提取的完整文本内容")

# 创建MCP Server
server = Server("paper-summarizer")

@server.list_tools()
async def handle_list_tools() -> list[types.Tool]:
    """返回可用工具清单（至少2个）"""
    return [
        types.Tool(
            name="extract_pdf",
            description="从PDF文件中提取文本内容",
            inputSchema={
                "type": "object",
                "properties": {
                    "file_path": {"type": "string", "description": "PDF文件的完整路径"}
                },
                "required": ["file_path"]
            }
        ),
        types.Tool(
            name="summarize_paper",
            description="对论文文本进行结构化摘要分析，返回核心问题、方法论、结果等",
            inputSchema={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "论文的完整文本内容"}
                },
                "required": ["text"]
            }
        )
    ]

@server.call_tool()
async def handle_call_tool(name: str, arguments: dict | None) -> list[types.TextContent]:
    """执行工具调用"""
    if name == "extract_pdf":
        args = PDFExtractArgs(**arguments)  # 参数白名单校验，防止幻觉参数
        text = extract_text_from_pdf(args.file_path)
        return [types.TextContent(type="text", text=text)]
    
    elif name == "summarize_paper":
        args = SummarizeArgs(**arguments)
        summary = summarize_paper(args.text)
        return [types.TextContent(type="text", text=summary)]
    
    else:
        raise ValueError(f"Unknown tool: {name}")

async def run_mcp_server():
    """运行MCP Server（独立进程）"""
    async with server.run_stdio():
        await server.wait_for_disconnection()

# ============ 第五部分：Agent主循环 ============

class PaperSummarizerAgent:
    def __init__(self, api_key: str = None):
        # 如果没有提供API Key，尝试从环境变量读取
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not self.api_key:
            print("警告：未设置OPENAI_API_KEY，将使用模拟模式")
            self.client = None
        else:
            self.client = AsyncOpenAI(api_key=self.api_key)
        self.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        self.tools = []
        self.session = None
    
    async def connect_mcp(self):
        """连接MCP Server并拉取工具清单"""
        # 启动MCP Server作为子进程
        server_params = StdioServerParameters(
            command="python",
            args=["-c", """
import asyncio
from agent import run_mcp_server
asyncio.run(run_mcp_server())
"""]
        )
        self.read, self.write = await stdio_client(server_params)
        self.session = await ClientSession(self.read, self.write)
        await self.session.initialize()
        
        # 获取工具列表
        result = await self.session.list_tools()
        self.tools = result.tools
        print(f"✅ 已加载 {len(self.tools)} 个工具")
        for t in self.tools:
            print(f"   - {t.name}: {t.description}")
    
    async def run(self, user_input: str):
        """运行Agent主循环"""
        self.messages.append({"role": "user", "content": user_input})
        
        # 模拟模式（无API Key时）
        if not self.client:
            return await self._simulate_response(user_input)
        
        for step in range(10):
            response = await self.client.chat.completions.create(
                model="gpt-4",
                messages=self.messages,
                tools=self._format_tools(),
                tool_choice="auto"
            )
            
            msg = response.choices[0].message
            self.messages.append(msg)
            
            if msg.tool_calls:
                for tool_call in msg.tool_calls:
                    tool_name = tool_call.function.name
                    args = json.loads(tool_call.function.arguments)
                    print(f"🔧 调用工具: {tool_name}({args})")
                    
                    result = await self.session.call_tool(tool_name, args)
                    
                    self.messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call.id,
                        "content": str(result)
                    })
            else:
                return msg.content
        
        return "达到最大步骤限制"
    
    async def _simulate_response(self, user_input: str):
        """模拟模式：演示工具调用流程"""
        print("\n🔧 [模拟模式] 检测到以下工具可用:")
        print("   1. extract_pdf - 提取PDF文本")
        print("   2. summarize_paper - 生成论文摘要")
        
        if "pdf" in user_input.lower() or "论文" in user_input:
            return """
📄 [模拟摘要] 
这篇论文的核心贡献是提出了一种基于Transformer的新方法...
主要创新点包括：
1. 引入注意力机制改进特征提取
2. 在多个基准数据集上达到SOTA性能
3. 推理速度比之前方法提升30%

请设置OPENAI_API_KEY环境变量以使用真实LLM。
"""
        return f"收到您的消息：{user_input}\n请指定要处理的PDF文件路径。"
    
    def _format_tools(self):
        """将MCP工具转换为OpenAI函数格式"""
        return [{
            "type": "function",
            "function": {
                "name": t.name,
                "description": t.description,
                "parameters": t.inputSchema
            }
        } for t in self.tools]

# ============ 第六部分：主入口 ============

async def main():
    print("=" * 50)
    print("📚 论文摘要Agent启动中...")
    print("=" * 50)
    
    agent = PaperSummarizerAgent()
    await agent.connect_mcp()
    
    print("\n💡 使用方法:")
    print("   - 输入 'pdf /path/to/paper.pdf' 处理PDF文件")
    print("   - 输入 'quit' 或 'exit' 退出")
    print("-" * 50)
    
    while True:
        user_input = input("\n📝 你: ")
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("👋 再见!")
            break
        
        # 快捷命令：pdf /path/to/file.pdf
        if user_input.startswith("pdf "):
            file_path = user_input[4:].strip()
            user_input = f"请帮我总结这篇论文：{file_path}"
        
        print("\n⏳ 处理中...")
        result = await agent.run(user_input)
        print(f"\n🤖 Agent:\n{result}")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("\n👋 已退出")
