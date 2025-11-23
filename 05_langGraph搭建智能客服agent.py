from langchain_core.messages import HumanMessage, SystemMessage,AIMessage
from langgraph.graph import StateGraph, START, END, MessagesState
from langgraph.checkpoint.memory import MemorySaver
from langchain_ollama import ChatOllama
import gradio as gr

# 初始化模型
model = ChatOllama(
    model='qwen3:1.7b',
    temperature=0.5
)

# 协调智能体提示词
coordinator_prompt = """
你是协调智能体，职责包括：
1、读取用户的最新问题和历史对话
2、判断问题适合其他哪个智能体处理：
    -产品相关（产品功能、使用场景、使用方法，版本升级）-->product
    -技术相关（报错、故障、安装、性能）-->tech
    -购买相关(价格、折扣、套餐、付款方式）-->sales
    -其他问题-->fallback
输出格式:
第一行: ROUTE=<product|tech|sales|fallback>
从第二行开始，用简体中文简单描述选择路由的原因
不要直接给出用户答案，只做简单分析和分发路由
"""

# 各专家提示词
product_prompt = """
你是产品专家，负责：
-产品功能介绍
-使用场景介绍
-操作步骤说明

使用简体中文，清晰表达，简要说明
"""
tech_prompt = """
你是技术专家，负责：
-错误排除
-故障诊断
-性能问题解决
-安装部署相关问题

使用简体中文，清晰表达，简要说明
"""
sales_prompt = """
你是销售专员，负责：
-价格/折扣/套餐说明
-采购合同/付款流程说明
使用简体中文，清晰表达，简要说明
"""
fallback_prompt = """
你是兜底专家，负责：
-解决用户的其他问题
使用简体中文，清晰表达，简要说明
"""

# 通用节点函数
def _specialist_agent_node(state: MessagesState, system_prompt: str):
    messages = state['messages']
    system_msg = SystemMessage(content=system_prompt)
    input_msgs = [system_msg] + messages
    result = model.invoke(input_msgs)
    return {'messages': [result]}

# 定义各节点
def coordinator_agent_node(state: MessagesState):
    return _specialist_agent_node(state, coordinator_prompt)

def product_agent_node(state: MessagesState):
    return _specialist_agent_node(state, product_prompt)

def tech_agent_node(state: MessagesState):
    return _specialist_agent_node(state, tech_prompt)

def sales_agent_node(state: MessagesState):
    return _specialist_agent_node(state, sales_prompt)

def fallback_agent_node(state: MessagesState):
    return _specialist_agent_node(state, fallback_prompt)

# 路由函数
def router_from_coordinator(state: MessagesState):
    last_ai = state['messages'][-1].content
    if 'ROUTE=product' in last_ai:
        return 'product'
    elif 'ROUTE=tech' in last_ai:
        return 'tech'
    elif 'ROUTE=sales' in last_ai:
        return 'sales'
    elif 'ROUTE=fallback' in last_ai:
        return 'fallback'
    else:
        return 'fallback'  # 默认兜底

# 构建图
graph = StateGraph(MessagesState)
graph.add_node('coordinator', coordinator_agent_node)
graph.add_node('product', product_agent_node)
graph.add_node('tech', tech_agent_node)
graph.add_node('sales', sales_agent_node)
graph.add_node('fallback', fallback_agent_node)

graph.add_edge(START, 'coordinator')
graph.add_conditional_edges(
    'coordinator',
    router_from_coordinator,
    {
        'product': 'product',
        'tech': 'tech',
        'sales': 'sales',
        'fallback': 'fallback'
    }
)
graph.add_edge('product', END)
graph.add_edge('tech', END)
graph.add_edge('sales', END)
graph.add_edge('fallback', END)

# 添加记忆（每个 thread_id 对应一个会话）
memory = MemorySaver()
compiled_graph = graph.compile(checkpointer=memory)

# === Gradio 集成 ===
def chatbot_response(message: str, history):
    thread_id = f"session_{hash(str(history)) % 1000000}"  # 更稳定的 session ID
    config = {"configurable": {"thread_id": thread_id}}

    # 正确构建消息历史：HumanMessage + AIMessage
    full_messages = []
    for human, ai in history:
        full_messages.append(HumanMessage(content=human))
        full_messages.append(AIMessage(content=ai))  # 关键修正！
    full_messages.append(HumanMessage(content=message))

    try:
        result = compiled_graph.invoke({"messages": full_messages}, config=config)
        response = result["messages"][-1].content

        # 尝试提取路由信息用于前端展示（可选）
        coordinator_msg = result["messages"][-2].content if len(result["messages"]) >= 2 else ""
        routed_to = "未知"
        if "ROUTE=product" in coordinator_msg:
            routed_to = "产品专家"
        elif "ROUTE=tech" in coordinator_msg:
            routed_to = "技术专家"
        elif "ROUTE=sales" in coordinator_msg:
            routed_to = "销售专员"
        elif "ROUTE=fallback" in coordinator_msg:
            routed_to = "通用助手"

        return response, f"已由 **{routed_to}** 处理"
    except Exception as e:
        return f"❌ 系统出错：{str(e)}", "路由失败"

# === 构建 Blocks 界面 ===
with gr.Blocks(
    title="🤖 智能客服系统",
    theme=gr.themes.Soft(primary_hue="blue", secondary_hue="slate"),
    css="""
    .status-box { 
        background: #f0f9ff; 
        border-left: 4px solid #3b82f6; 
        padding: 8px 12px; 
        margin-top: 8px;
        border-radius: 0 6px 6px 0;
        font-size: 0.9em;
        color: #1e40af;
    }
    """
) as demo:
    gr.Markdown("# 🤖 智能客服系统")
    gr.Markdown("请输入您的问题（产品、技术、销售或其他），系统将自动分配专家为您解答。")

    chatbot = gr.Chatbot(
        height=500,
        bubble_full_width=False,
        avatar_images=("👤", "🤖")
    )
    msg = gr.Textbox(label="输入您的问题", placeholder="例如：安装时出现错误 code 500 怎么办？")
    clear = gr.ClearButton([msg, chatbot])

    status_box = gr.Markdown("", elem_classes=["status-box"])

    examples = gr.Examples(
        examples=[
            ["你们的产品支持哪些操作系统？"],
            ["安装时出现错误 code 500 怎么办？"],
            ["企业版套餐多少钱？"],
            ["今天天气怎么样？"]
        ],
        inputs=msg,
        label="快速尝试"
    )

    def respond(message, chat_history):
        if not message.strip():
            return "", chat_history, ""
        bot_message, route_info = chatbot_response(message, chat_history)
        chat_history.append((message, bot_message))
        return "", chat_history, route_info

    msg.submit(respond, [msg, chatbot], [msg, chatbot, status_box])
    clear.click(lambda: (None, None, ""), None, [chatbot, status_box, msg])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
