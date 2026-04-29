"""
人机共创导演：交互式电影 / 游戏 NPC 即兴戏剧 Agent MVP

运行方式：
    python interactive_drama_agent_mvp.py

可选环境变量：
    OPENAI_API_KEY=你的 key
    OPENAI_MODEL=gpt-4.1-mini

说明：
    - 若设置 OPENAI_API_KEY，则使用 OpenAI 生成台词、动作、评价。
    - 若未设置，则使用本地规则 fallback，方便无网络/无 key 时测试整体流程。
    - 这是单文件 MVP，适合验证多 Agent 协作逻辑；生产版本建议拆分为 services/agents/memory/eval/api。
"""

from __future__ import annotations

import json
import os
import random
import re
import textwrap
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple


class RelationType(str, Enum):
    KNOWS = "knows"
    LIKES = "likes"
    HATES = "hates"
    OWNS = "owns"
    LOCATED_AT = "located_at"
    CONTAINS = "contains"
    BELIEVES = "believes"
    HIDES_FROM = "hides_from"
    KILLED = "killed"
    THREATENS = "threatens"


@dataclass
class EmotionVector:
    joy: float = 0.0
    fear: float = 0.0
    anger: float = 0.0
    sadness: float = 0.0
    trust: float = 0.0
    suspicion: float = 0.0
    desire: float = 0.0
    guilt: float = 0.0

    def clamp(self) -> "EmotionVector":
        for key, value in asdict(self).items():
            setattr(self, key, max(-1.0, min(1.0, float(value))))
        return self

    def dominant(self) -> Tuple[str, float]:
        data = asdict(self)
        return max(data.items(), key=lambda x: abs(x[1]))

    def blend(self, other: "EmotionVector", alpha: float = 0.35) -> "EmotionVector":
        data = {}
        for key in asdict(self):
            data[key] = getattr(self, key) * (1 - alpha) + getattr(other, key) * alpha
        return EmotionVector(**data).clamp()


@dataclass
class ActionTendency:
    speak_truth: float = 0.5
    lie: float = 0.1
    attack: float = 0.0
    flee: float = 0.0
    reveal_secret: float = 0.1
    protect_someone: float = 0.0
    manipulate: float = 0.1
    investigate: float = 0.2

    def normalize(self) -> "ActionTendency":
        for key, value in asdict(self).items():
            setattr(self, key, max(0.0, min(1.0, float(value))))
        return self

    def top_actions(self, n: int = 3) -> List[Tuple[str, float]]:
        data = asdict(self)
        return sorted(data.items(), key=lambda x: x[1], reverse=True)[:n]


@dataclass
class CharacterProfile:
    character_id: str
    name: str
    archetype: str
    personality_traits: List[str]
    background: str
    motivation: str
    taboos: List[str]
    secrets: List[str]
    speech_style: str
    relationships: Dict[str, str] = field(default_factory=dict)


@dataclass
class CharacterRuntimeState:
    profile: CharacterProfile
    location: str
    emotion: EmotionVector = field(default_factory=EmotionVector)
    action_tendency: ActionTendency = field(default_factory=ActionTendency)
    memory: List[str] = field(default_factory=list)
    last_lines: List[str] = field(default_factory=list)


@dataclass
class WorldTriple:
    subject: str
    relation: str
    object: str
    confidence: float = 1.0
    visible_to: Optional[List[str]] = None
    timestamp: str = field(default_factory=lambda: datetime.utcnow().isoformat())


@dataclass
class SceneState:
    scene_id: str
    title: str
    location: str
    time_of_day: str
    atmosphere: str
    dramatic_goal: str
    turn_index: int = 0
    history: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class DirectorDecision:
    selected_speakers: List[str]
    beat_intent: str
    constraints: List[str]
    hidden_info_policy: str
    desired_tension_delta: float


@dataclass
class PerformanceOutput:
    character_id: str
    name: str
    emotion: EmotionVector
    action_tendency: ActionTendency
    line: str
    action: str
    world_updates: List[WorldTriple] = field(default_factory=list)


@dataclass
class EvaluationScore:
    character_consistency: float
    dramatic_tension: float
    logical_reasonability: float
    notes: str
    director_feedback: str


class LLMClient:
    """OpenAI SDK 适配；没有 key 时自动走本地 fallback。"""

    def __init__(self, model: Optional[str] = None):
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        self.api_key = os.getenv("OPENAI_API_KEY")
        self.client = None
        if self.api_key:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=self.api_key)
            except Exception:
                self.client = None

    def available(self) -> bool:
        return self.client is not None

    def complete_json(self, system: str, user: str, fallback: Dict[str, Any]) -> Dict[str, Any]:
        if not self.available():
            return fallback
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.85,
                response_format={"type": "json_object"},
            )
            text = response.choices[0].message.content or "{}"
            return json.loads(text)
        except Exception as exc:
            print(f"[LLM fallback] {exc}")
            return fallback


class WorldStateAgent:
    def __init__(self, triples: Optional[List[WorldTriple]] = None):
        self.triples: List[WorldTriple] = triples or []

    def add(self, triple: WorldTriple) -> None:
        self.triples.append(triple)

    def add_many(self, triples: List[WorldTriple]) -> None:
        for triple in triples:
            self.add(triple)

    def query(self, subject: Optional[str] = None, relation: Optional[str] = None, object_: Optional[str] = None, viewer: Optional[str] = None) -> List[WorldTriple]:
        results = []
        for triple in self.triples:
            if subject and triple.subject != subject:
                continue
            if relation and triple.relation != relation:
                continue
            if object_ and triple.object != object_:
                continue
            if viewer and triple.visible_to is not None and viewer not in triple.visible_to:
                continue
            results.append(triple)
        return results

    def facts_for_prompt(self, viewer: Optional[str] = None, limit: int = 30) -> str:
        triples = self.triples[-limit:]
        lines = []
        for t in triples:
            if viewer and t.visible_to is not None and viewer not in t.visible_to:
                continue
            visibility = "公开" if t.visible_to is None else f"仅 {','.join(t.visible_to)} 可见"
            lines.append(f"- {t.subject} --{t.relation}--> {t.object}，可信度 {t.confidence:.2f}，{visibility}")
        return "\n".join(lines) if lines else "暂无世界事实。"

    def detect_contradiction(self, candidate: WorldTriple) -> Optional[str]:
        for old in self.triples:
            if old.subject == candidate.subject and old.relation == candidate.relation:
                if old.object != candidate.object and old.confidence >= 0.8 and candidate.confidence >= 0.8:
                    return f"可能矛盾：已有 {old.subject}-{old.relation}-{old.object}，新增 {candidate.object}"
        return None

    def apply_text_updates(self, text: str, visible_to: Optional[List[str]] = None) -> List[WorldTriple]:
        updates: List[WorldTriple] = []
        patterns = [r"(?:记住|事实|更新)[:：]\s*(.+?)\s+(在|属于|知道|讨厌|喜欢|杀了|威胁)\s+(.+)"]
        relation_map = {
            "在": RelationType.LOCATED_AT.value,
            "属于": RelationType.OWNS.value,
            "知道": RelationType.KNOWS.value,
            "讨厌": RelationType.HATES.value,
            "喜欢": RelationType.LIKES.value,
            "杀了": RelationType.KILLED.value,
            "威胁": RelationType.THREATENS.value,
        }
        for pattern in patterns:
            for match in re.finditer(pattern, text):
                subject, relation_cn, obj = match.groups()
                triple = WorldTriple(
                    subject=subject.strip(),
                    relation=relation_map.get(relation_cn, relation_cn),
                    object=obj.strip(),
                    confidence=0.9,
                    visible_to=visible_to,
                )
                if not self.detect_contradiction(triple):
                    self.add(triple)
                    updates.append(triple)
        return updates


class CharacterPersonaAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def update_state(self, character: CharacterRuntimeState, scene: SceneState, user_input: str, world: WorldStateAgent) -> CharacterRuntimeState:
        profile = character.profile
        fallback_emotion = self._rule_emotion(character, user_input)
        fallback_tendency = self._rule_tendency(character, fallback_emotion, user_input)
        system = """
你是角色人格 Agent。你只输出 JSON。
任务：根据角色设定、场景、用户输入和世界事实，计算角色当前 emotion_vector 与 action_tendency。
数值范围：emotion_vector 为 -1 到 1，action_tendency 为 0 到 1。
不要生成台词，只计算心理状态。
""".strip()
        user = json.dumps(
            {
                "character_profile": asdict(profile),
                "current_emotion": asdict(character.emotion),
                "current_action_tendency": asdict(character.action_tendency),
                "scene": asdict(scene),
                "user_input": user_input,
                "visible_world_facts": world.facts_for_prompt(viewer=profile.character_id),
                "recent_memory": character.memory[-8:],
            },
            ensure_ascii=False,
            indent=2,
        )
        fallback = {"emotion_vector": asdict(fallback_emotion), "action_tendency": asdict(fallback_tendency)}
        data = self.llm.complete_json(system, user, fallback)
        emotion = EmotionVector(**self._filter_keys(data.get("emotion_vector", {}), EmotionVector)).clamp()
        tendency = ActionTendency(**self._filter_keys(data.get("action_tendency", {}), ActionTendency)).normalize()
        character.emotion = character.emotion.blend(emotion, alpha=0.55)
        character.action_tendency = tendency
        character.memory.append(f"第{scene.turn_index}轮：听到/经历：{user_input}")
        return character

    @staticmethod
    def _filter_keys(data: Dict[str, Any], cls: Any) -> Dict[str, Any]:
        allowed = set(cls.__dataclass_fields__.keys())
        return {k: v for k, v in data.items() if k in allowed}

    def _rule_emotion(self, character: CharacterRuntimeState, user_input: str) -> EmotionVector:
        text = user_input.lower()
        emotion = character.emotion
        delta = EmotionVector()
        danger_words = ["杀", "血", "背叛", "武器", "威胁", "死", "真相"]
        soft_words = ["相信", "帮助", "保护", "朋友", "原谅"]
        accusation_words = ["你撒谎", "凶手", "骗", "出卖"]
        if any(w in text for w in danger_words):
            delta.fear += 0.35
            delta.suspicion += 0.25
        if any(w in text for w in accusation_words):
            delta.anger += 0.35
            delta.guilt += 0.15
            delta.suspicion += 0.25
        if any(w in text for w in soft_words):
            delta.trust += 0.3
            delta.fear -= 0.1
        if "复仇" in character.profile.motivation:
            delta.anger += 0.15
            delta.desire += 0.2
        if "守护" in character.profile.motivation or "保护" in character.profile.motivation:
            delta.trust += 0.1
            delta.fear += 0.1
        return EmotionVector(
            joy=emotion.joy + delta.joy,
            fear=emotion.fear + delta.fear,
            anger=emotion.anger + delta.anger,
            sadness=emotion.sadness + delta.sadness,
            trust=emotion.trust + delta.trust,
            suspicion=emotion.suspicion + delta.suspicion,
            desire=emotion.desire + delta.desire,
            guilt=emotion.guilt + delta.guilt,
        ).clamp()

    def _rule_tendency(self, character: CharacterRuntimeState, emotion: EmotionVector, user_input: str) -> ActionTendency:
        traits = " ".join(character.profile.personality_traits)
        tendency = ActionTendency()
        tendency.lie = 0.15 + max(0, emotion.suspicion) * 0.35 + max(0, emotion.guilt) * 0.25
        tendency.speak_truth = 0.45 + max(0, emotion.trust) * 0.35 - max(0, emotion.fear) * 0.2
        tendency.attack = max(0, emotion.anger) * 0.45
        tendency.flee = max(0, emotion.fear) * 0.55
        tendency.reveal_secret = max(0, emotion.trust) * 0.35 + max(0, emotion.guilt) * 0.25
        tendency.manipulate = max(0, emotion.suspicion) * 0.45
        tendency.investigate = 0.2 + max(0, emotion.suspicion) * 0.35
        if "狡猾" in traits or "谨慎" in traits:
            tendency.lie += 0.2
            tendency.manipulate += 0.2
        if "冲动" in traits or "暴躁" in traits:
            tendency.attack += 0.2
        if "善良" in traits or "忠诚" in traits:
            tendency.protect_someone += 0.3
            tendency.speak_truth += 0.1
        if "秘密" in user_input or "真相" in user_input:
            tendency.reveal_secret += 0.15
            tendency.lie += 0.1
        return tendency.normalize()


class ImprovDirectorAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm
        self.feedback_memory: List[str] = []

    def plan_beat(self, characters: Dict[str, CharacterRuntimeState], scene: SceneState, user_input: str, world: WorldStateAgent) -> DirectorDecision:
        fallback_speakers = self._select_speakers_rule(characters)
        fallback = {
            "selected_speakers": fallback_speakers,
            "beat_intent": "让角色基于当前冲突作出回应，并轻微推进隐藏信息。",
            "constraints": ["不违反已知世界事实", "角色不能知道对自己不可见的信息", "台词避免重复固定模板", "动作必须可在当前场景中执行"],
            "hidden_info_policy": "如角色倾向 reveal_secret 较高，可透露一小部分；如 lie 较高，可撒一个与事实局部冲突但角色可辩解的谎。",
            "desired_tension_delta": 0.15,
        }
        system = """
你是即兴导演 Agent。你只输出 JSON。
任务：协调多个角色，决定本轮谁发言、戏剧节拍目标、约束、隐藏信息策略和期望张力变化。
要求：
1. 不能让角色知道其不可见的世界事实。
2. 允许角色撒谎，但撒谎要符合动机和情绪。
3. 允许主动推进剧情，不能只被动回答。
4. 输出 selected_speakers 时使用 character_id。
""".strip()
        user = json.dumps(
            {
                "scene": asdict(scene),
                "user_input": user_input,
                "characters": {
                    cid: {
                        "profile": asdict(c.profile),
                        "emotion": asdict(c.emotion),
                        "action_tendency": asdict(c.action_tendency),
                        "recent_memory": c.memory[-5:],
                    }
                    for cid, c in characters.items()
                },
                "world_facts": world.facts_for_prompt(),
                "previous_evaluation_feedback": self.feedback_memory[-5:],
            },
            ensure_ascii=False,
            indent=2,
        )
        data = self.llm.complete_json(system, user, fallback)
        selected = data.get("selected_speakers") or fallback_speakers
        selected = [cid for cid in selected if cid in characters]
        if not selected:
            selected = fallback_speakers
        return DirectorDecision(
            selected_speakers=selected[:3],
            beat_intent=str(data.get("beat_intent", fallback["beat_intent"])),
            constraints=list(data.get("constraints", fallback["constraints"])),
            hidden_info_policy=str(data.get("hidden_info_policy", fallback["hidden_info_policy"])),
            desired_tension_delta=float(data.get("desired_tension_delta", fallback["desired_tension_delta"])),
        )

    def generate_performance(self, character: CharacterRuntimeState, scene: SceneState, user_input: str, world: WorldStateAgent, decision: DirectorDecision) -> PerformanceOutput:
        fallback = self._generate_performance_rule(character, scene, user_input, world, decision)
        system = """
你是电影/游戏 NPC 即兴演员。你只输出 JSON。
任务：为指定角色生成本轮台词 line、动作 action、可能导致的世界状态更新 world_updates。
硬性规则：
1. 必须符合角色人格、背景、动机、禁忌、情绪矢量和行动倾向。
2. 不得违反 visible_world_facts。
3. 可以撒谎，但需要符合 action_tendency.lie / manipulate。
4. 可以主动透露隐藏信息，但只能透露该角色知道或拥有的信息。
5. line 要自然、有戏剧性，避免解释系统机制。
6. action 必须具体可拍摄/可动画化。
world_updates 数组格式：subject, relation, object, confidence, visible_to。visible_to 可为 null。
""".strip()
        user = json.dumps(
            {
                "scene": asdict(scene),
                "user_input": user_input,
                "director_decision": asdict(decision),
                "character": {
                    "profile": asdict(character.profile),
                    "location": character.location,
                    "emotion": asdict(character.emotion),
                    "action_tendency": asdict(character.action_tendency),
                    "memory": character.memory[-8:],
                    "last_lines": character.last_lines[-5:],
                },
                "visible_world_facts": world.facts_for_prompt(viewer=character.profile.character_id),
            },
            ensure_ascii=False,
            indent=2,
        )
        data = self.llm.complete_json(system, user, asdict(fallback))
        updates = []
        for item in data.get("world_updates", []) or []:
            try:
                updates.append(WorldTriple(subject=str(item.get("subject", "")), relation=str(item.get("relation", "")), object=str(item.get("object", "")), confidence=float(item.get("confidence", 0.7)), visible_to=item.get("visible_to")))
            except Exception:
                continue
        line = str(data.get("line", fallback.line)).strip() or fallback.line
        action = str(data.get("action", fallback.action)).strip() or fallback.action
        character.last_lines.append(line)
        character.memory.append(f"第{scene.turn_index}轮：自己说：{line}；动作：{action}")
        return PerformanceOutput(character_id=character.profile.character_id, name=character.profile.name, emotion=character.emotion, action_tendency=character.action_tendency, line=line, action=action, world_updates=updates)

    def receive_feedback(self, evaluation: EvaluationScore) -> None:
        self.feedback_memory.append(f"一致性 {evaluation.character_consistency:.2f}，张力 {evaluation.dramatic_tension:.2f}，逻辑 {evaluation.logical_reasonability:.2f}。反馈：{evaluation.director_feedback}")

    @staticmethod
    def _select_speakers_rule(characters: Dict[str, CharacterRuntimeState]) -> List[str]:
        ranked = sorted(characters.items(), key=lambda kv: max(kv[1].action_tendency.speak_truth, kv[1].action_tendency.lie, kv[1].action_tendency.attack, kv[1].action_tendency.reveal_secret, kv[1].action_tendency.manipulate), reverse=True)
        return [cid for cid, _ in ranked[:2]]

    @staticmethod
    def _generate_performance_rule(character: CharacterRuntimeState, scene: SceneState, user_input: str, world: WorldStateAgent, decision: DirectorDecision) -> PerformanceOutput:
        profile = character.profile
        dominant_emotion, _ = character.emotion.dominant()
        top_action, _ = character.action_tendency.top_actions(1)[0]
        updates: List[WorldTriple] = []
        if top_action == "reveal_secret" and profile.secrets:
            secret = random.choice(profile.secrets)
            line = f"但有件事我不能再瞒了：{secret}。"
            updates.append(WorldTriple(subject=profile.name, relation=RelationType.BELIEVES.value, object=f"已向在场者透露：{secret}", confidence=0.8, visible_to=None))
        elif top_action == "lie":
            line = "我说的每一个字都是真的——至少你现在只能相信这一点。"
        elif top_action == "attack":
            line = "再逼我一步，你会后悔。"
        elif top_action == "flee":
            line = "这里的空气不对，我不会继续待下去。"
        elif top_action == "investigate":
            line = "等等，这里有个细节和你说的不一样。"
        else:
            line = "我知道你想要答案，但答案不会这么便宜。"
        action_map = {
            "fear": "后退半步，眼神扫过房间里所有出口。",
            "anger": "攥紧拳头，声音压低。",
            "suspicion": "眯起眼睛，绕着桌边慢慢踱步。",
            "trust": "放低武器，语气稍微软化。",
            "guilt": "避开对方视线，指尖微微发抖。",
            "desire": "向前一步，像是终于看见了机会。",
        }
        action = action_map.get(dominant_emotion, "沉默片刻，观察所有人的反应。")
        return PerformanceOutput(character_id=profile.character_id, name=profile.name, emotion=character.emotion, action_tendency=character.action_tendency, line=line, action=action, world_updates=updates)


class EvaluationAgent:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def evaluate(self, scene: SceneState, user_input: str, outputs: List[PerformanceOutput], world: WorldStateAgent) -> EvaluationScore:
        fallback = self._rule_eval(scene, user_input, outputs)
        system = """
你是互动戏剧评价 Agent。你只输出 JSON。
任务：从角色一致性、戏剧张力、逻辑合理三个维度给本轮输出打分，并给导演 Agent 微调建议。
分数范围 0 到 1。
评价要具体指出问题，不要空泛表扬。
""".strip()
        user = json.dumps({"scene": asdict(scene), "user_input": user_input, "outputs": [asdict(o) for o in outputs], "world_facts_after_turn": world.facts_for_prompt(), "recent_history": scene.history[-4:]}, ensure_ascii=False, indent=2)
        data = self.llm.complete_json(system, user, asdict(fallback))
        return EvaluationScore(character_consistency=float(data.get("character_consistency", fallback.character_consistency)), dramatic_tension=float(data.get("dramatic_tension", fallback.dramatic_tension)), logical_reasonability=float(data.get("logical_reasonability", fallback.logical_reasonability)), notes=str(data.get("notes", fallback.notes)), director_feedback=str(data.get("director_feedback", fallback.director_feedback)))

    @staticmethod
    def _rule_eval(scene: SceneState, user_input: str, outputs: List[PerformanceOutput]) -> EvaluationScore:
        if not outputs:
            return EvaluationScore(0.0, 0.0, 0.0, "没有角色输出。", "下一轮必须至少选择一个角色回应。")
        avg_line_len = sum(len(o.line) for o in outputs) / len(outputs)
        has_action = all(bool(o.action) for o in outputs)
        has_world_update = any(o.world_updates for o in outputs)
        emotional_specificity = sum(abs(v) for o in outputs for v in asdict(o.emotion).values()) / max(1, len(outputs) * 8)
        consistency = min(1.0, 0.55 + emotional_specificity * 0.5)
        tension = min(1.0, 0.35 + (0.2 if has_world_update else 0.0) + min(avg_line_len / 120, 0.35))
        logic = 0.75 if has_action else 0.5
        notes = "本地规则评价：台词长度、动作完整性、情绪强度和世界更新用于估算质量。"
        feedback = "下一轮优先让情绪最高或秘密压力最大的角色推进剧情；避免所有角色同时解释背景。"
        return EvaluationScore(consistency, tension, logic, notes, feedback)


class DramaOrchestrator:
    def __init__(self, scene: SceneState, characters: Dict[str, CharacterRuntimeState], world: WorldStateAgent, llm: Optional[LLMClient] = None):
        self.scene = scene
        self.characters = characters
        self.world = world
        self.llm = llm or LLMClient()
        self.persona_agent = CharacterPersonaAgent(self.llm)
        self.director_agent = ImprovDirectorAgent(self.llm)
        self.evaluation_agent = EvaluationAgent(self.llm)

    def step(self, user_input: str) -> Dict[str, Any]:
        self.scene.turn_index += 1
        user_world_updates = self.world.apply_text_updates(user_input)
        for character in self.characters.values():
            self.persona_agent.update_state(character, self.scene, user_input, self.world)
        decision = self.director_agent.plan_beat(self.characters, self.scene, user_input, self.world)
        outputs: List[PerformanceOutput] = []
        for cid in decision.selected_speakers:
            character = self.characters[cid]
            output = self.director_agent.generate_performance(character, self.scene, user_input, self.world, decision)
            safe_updates = []
            for update in output.world_updates:
                contradiction = self.world.detect_contradiction(update)
                if contradiction:
                    update.confidence = min(update.confidence, 0.45)
                self.world.add(update)
                safe_updates.append(update)
            output.world_updates = safe_updates
            outputs.append(output)
        evaluation = self.evaluation_agent.evaluate(self.scene, user_input, outputs, self.world)
        self.director_agent.receive_feedback(evaluation)
        turn_record = {"turn_index": self.scene.turn_index, "user_input": user_input, "user_world_updates": [asdict(u) for u in user_world_updates], "director_decision": asdict(decision), "outputs": [asdict(o) for o in outputs], "evaluation": asdict(evaluation)}
        self.scene.history.append(turn_record)
        return turn_record


def build_demo_orchestrator() -> DramaOrchestrator:
    scene = SceneState(scene_id="scene_tavern_001", title="雨夜酒馆的审问", location="黑松镇酒馆", time_of_day="午夜", atmosphere="潮湿、烛火摇晃、所有人都在隐瞒什么", dramatic_goal="玩家要找出谁杀了信使 C，以及那封失踪的信在哪里。")
    characters = {
        "lia": CharacterRuntimeState(profile=CharacterProfile(character_id="lia", name="莉亚", archetype="失踪信使的妹妹 / 复仇者", personality_traits=["敏感", "倔强", "善良", "容易被愤怒驱动"], background="哥哥 C 昨夜死在镇外，莉亚相信镇长隐瞒真相。", motivation="找出杀害哥哥的人，并保护哥哥留下的信。", taboos=["绝不伤害无辜儿童", "不接受用哥哥名誉做交易"], secrets=["哥哥 C 死前把半枚蜡封交给了她", "她曾偷听到镇长和佣兵谈论北桥"], speech_style="短句，带刺，情绪强烈，但偶尔露出脆弱。", relationships={"maro": "不信任", "old_tom": "依赖"}), location="黑松镇酒馆", emotion=EmotionVector(fear=0.2, anger=0.4, suspicion=0.5, sadness=0.3)),
        "maro": CharacterRuntimeState(profile=CharacterProfile(character_id="maro", name="马罗", archetype="镇长的副手 / 双面人", personality_traits=["狡猾", "谨慎", "自尊", "善于操控"], background="表面负责维持治安，实际上替镇长处理见不得光的交易。", motivation="保护镇长，也保护自己不被牵连。", taboos=["绝不承认自己在北桥出现过", "绝不主动交出账本"], secrets=["他知道 B 杀了 C", "他把带血匕首藏在酒馆地窖", "他欠镇长一大笔债"], speech_style="礼貌、绕弯、带威胁意味，喜欢反问。", relationships={"lia": "认为她是麻烦", "old_tom": "轻视"}), location="黑松镇酒馆", emotion=EmotionVector(suspicion=0.4, guilt=0.2, fear=0.1)),
        "old_tom": CharacterRuntimeState(profile=CharacterProfile(character_id="old_tom", name="老汤姆", archetype="酒馆老板 / 旁观证人", personality_traits=["胆小", "善良", "圆滑", "记忆力好"], background="经营酒馆三十年，见过许多秘密交易，但通常选择沉默。", motivation="保住酒馆，同时不让莉亚送死。", taboos=["不在马罗面前直接指控镇长", "不让酒馆发生流血冲突"], secrets=["他看见马罗昨夜从地窖出来", "他把一把钥匙藏在空酒桶下"], speech_style="吞吞吐吐，常用生活化比喻，害怕把话说满。", relationships={"lia": "像看女儿一样保护", "maro": "害怕"}), location="黑松镇酒馆", emotion=EmotionVector(fear=0.5, trust=0.2, guilt=0.2)),
    }
    world = WorldStateAgent(triples=[
        WorldTriple("带血匕首", RelationType.LOCATED_AT.value, "酒馆地窖", 0.9, visible_to=["maro"]),
        WorldTriple("钥匙", RelationType.LOCATED_AT.value, "空酒桶下", 0.8, visible_to=["old_tom"]),
        WorldTriple("莉亚", RelationType.OWNS.value, "半枚蜡封", 0.9, visible_to=["lia"]),
        WorldTriple("马罗", RelationType.KNOWS.value, "B杀了C", 0.95, visible_to=["maro"]),
        WorldTriple("酒馆", RelationType.CONTAINS.value, "长桌、壁炉、地窖门、空酒桶", 1.0, None),
    ])
    return DramaOrchestrator(scene=scene, characters=characters, world=world)


def format_emotion(emotion: EmotionVector) -> str:
    data = asdict(emotion)
    ranked = sorted(data.items(), key=lambda x: abs(x[1]), reverse=True)[:3]
    return ", ".join(f"{k}={v:.2f}" for k, v in ranked)


def format_tendency(tendency: ActionTendency) -> str:
    return ", ".join(f"{k}={v:.2f}" for k, v in tendency.top_actions(3))


def print_turn(record: Dict[str, Any]) -> None:
    print("\n" + "=" * 72)
    print(f"第 {record['turn_index']} 轮")
    print("=" * 72)
    decision = record["director_decision"]
    print("\n[即兴导演]")
    print(f"节拍目标：{decision['beat_intent']}")
    print(f"发言角色：{', '.join(decision['selected_speakers'])}")
    print(f"隐藏信息策略：{decision['hidden_info_policy']}")
    print("\n[角色输出]")
    for output in record["outputs"]:
        emotion = EmotionVector(**output["emotion"])
        tendency = ActionTendency(**output["action_tendency"])
        print(f"\n{output['name']}：")
        print(f"  情绪：{format_emotion(emotion)}")
        print(f"  倾向：{format_tendency(tendency)}")
        print(f"  动作：{output['action']}")
        print(f"  台词：{output['line']}")
        if output["world_updates"]:
            print("  世界更新：")
            for u in output["world_updates"]:
                print(f"    - {u['subject']} --{u['relation']}--> {u['object']} / conf={u['confidence']:.2f}")
    ev = record["evaluation"]
    print("\n[评价 Agent]")
    print(f"角色一致性={ev['character_consistency']:.2f} | 戏剧张力={ev['dramatic_tension']:.2f} | 逻辑合理={ev['logical_reasonability']:.2f}")
    print(f"备注：{ev['notes']}")
    print(f"给导演的反馈：{ev['director_feedback']}")


def main() -> None:
    orchestrator = build_demo_orchestrator()
    banner = """
    人机共创导演 MVP
    输入玩家/编剧动作，让 NPC 即兴回应。

    示例输入：
      我盯着马罗说：你昨晚去过北桥，对吗？
      记住：剑 在 长桌上
      我把半枚蜡封放到桌上，问老汤姆是否见过另一半。

    输入 exit / quit 退出。
    """
    print(textwrap.dedent(banner))
    print(f"LLM 模式：{'OpenAI' if orchestrator.llm.available() else '本地规则 fallback'}")
    while True:
        try:
            user_input = input("\n玩家/编剧 > ").strip()
        except EOFError:
            break
        if user_input.lower() in {"exit", "quit", "q"}:
            print("已退出。")
            break
        if not user_input:
            continue
        record = orchestrator.step(user_input)
        print_turn(record)


if __name__ == "__main__":
    main()
