# 人机共创导演：交互式电影 / 游戏 NPC 即兴戏剧 Agent MVP

这是一个可运行的 Python MVP，用于验证「多 Agent 协作 + 长链推理 + 实时代理状态」的交互式 NPC 即兴戏剧系统。

## 包含模块

- `CharacterPersonaAgent`：根据角色设定、情境和世界事实计算情绪矢量与行动倾向。
- `WorldStateAgent`：维护场景物品、关系、知识、地理和隐藏信息的动态知识图谱。
- `ImprovDirectorAgent`：协调角色发言，控制戏剧节拍、隐藏信息透露、撒谎与剧情推进。
- `EvaluationAgent`：从角色一致性、戏剧张力、逻辑合理三个维度评分，并反馈给导演。
- `DramaOrchestrator`：串联完整流程。

## 快速运行

```bash
python interactive_drama_agent_mvp.py
```

没有 OpenAI API key 时，程序会自动使用本地规则 fallback，仍可测试完整流程。

## 接入 OpenAI

```bash
pip install -r requirements.txt
export OPENAI_API_KEY="你的 key"
export OPENAI_MODEL="gpt-4.1-mini"
python interactive_drama_agent_mvp.py
```

Windows PowerShell：

```powershell
pip install -r requirements.txt
$env:OPENAI_API_KEY="你的 key"
$env:OPENAI_MODEL="gpt-4.1-mini"
python interactive_drama_agent_mvp.py
```

## 示例输入

```text
我盯着马罗说：你昨晚去过北桥，对吗？
```

```text
记住：剑 在 长桌上
```

```text
我把半枚蜡封放到桌上，问老汤姆是否见过另一半。
```

## 后续可扩展方向

- 拆分为 FastAPI 服务，给游戏客户端调用。
- 接 Unity / Unreal，通过 HTTP 或 WebSocket 驱动 NPC。
- 将世界状态迁移到 Neo4j / RedisGraph。
- 加入 RAG：读取剧本、角色小传、分场大纲。
- 加入导演模式：用户可指定“提高悬疑”“让角色更克制”“推进到反转”。
