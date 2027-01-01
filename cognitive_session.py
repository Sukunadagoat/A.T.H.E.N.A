from datetime import datetime
import json

from conversation_context import ConversationContext
from self_retrieval import SelfRetrieval
from experience import ExperienceProcessor
from state import AthenaState
from cognitive_core import AthenaCore
from communication_controller import CommunicationController


class CognitiveSession:
    def __init__(self, context=None, retrieval=None, experience=None,
                 state=None, core=None, communication=None):
        self.context = context or ConversationContext()
        self.retrieval = retrieval or SelfRetrieval()
        self.experience = experience or ExperienceProcessor()
        self.state = state or AthenaState()
        self.core = core or AthenaCore()
        self.core.self_model = self.retrieval.model
        self.communication = communication or CommunicationController(self.state)
        self.internal_reflections = []

    def retrieve_memories(self, question, limit=5):
        found = {}
        for token in set(self.retrieval.normalize(question)):
            if len(token) < 4:
                continue
            for memory in self.experience.memory.search(token):
                found[memory["id"]] = memory

        return [
            {
                "content": m["content"],
                "category": m["category"],
                "memory_type": m.get("memory_type"),
                "source": m["source"]
            }
            for m in list(found.values())[:limit]
        ]

    def _format_information(self, information):
        if isinstance(information, dict):
            parts = []
            for key, value in information.items():
                label = str(key).replace("_", " ")
                parts.append(f"{label}: {value}")
            return "; ".join(parts)
        if isinstance(information, (list, tuple)):
            return ", ".join(str(value) for value in information)
        if information is None:
            return ""
        return str(information)

    # ------------------------------------------------------------------
    # Execution of the INVESTIGATE action
    # ------------------------------------------------------------------
    def investigate(self, question, result):
        tokens = [
            token for token in self.retrieval.normalize(question)
            if len(token) >= 4
        ]
        findings = []
        sources_checked = []

        def add_finding(source, content):
            if not content:
                return
            content = content.strip()
            if not content:
                return
            for existing in findings:
                if existing["source"] == source and existing["content"] == content:
                    return
            findings.append({"source": source, "content": content})

        self_knowledge = result.get("self_knowledge") or []
        if self_knowledge:
            sources_checked.append("self_model")
            for item in self_knowledge:
                information = item.get("information") if isinstance(item, dict) else item
                add_finding("self_model", self._format_information(information))

        history = self.context.get_history()
        if history:
            sources_checked.append("conversation_context")
            for turn in history:
                content = str(turn.get("content", ""))
                if turn.get("role") == "user" and content.strip() == question.strip():
                    continue
                lowered = content.casefold()
                if any(token in lowered for token in tokens):
                    add_finding("conversation_context", content)

        memories = result.get("related_memories") or []
        sources_checked.append("memories_v2")
        for memory in memories:
            content = memory.get("content") if isinstance(memory, dict) else memory
            add_finding("memories_v2", str(content) if content else "")

        legacy_store = getattr(getattr(self.retrieval, "memory", None), "memories", None)
        if isinstance(legacy_store, list):
            sources_checked.append("memories.json")
            for memory in legacy_store:
                if isinstance(memory, dict):
                    content = memory.get("information", memory.get("text", ""))
                else:
                    content = str(memory)
                content = str(content or "")
                if tokens and any(token in content.casefold() for token in tokens):
                    add_finding("memories.json", content)

        gaps = list(result.get("decision", {}).get("missing_information", []))
        if not findings:
            gaps.insert(0, "No stored knowledge, memory or conversation matched the request.")

        investigation = {
            "findings": findings,
            "gaps": gaps,
            "sources_checked": sources_checked,
            "resolved": bool(findings),
        }
        result["investigation"] = investigation
        return investigation

    # ------------------------------------------------------------------
    # Execution of the REFLECT action
    # ------------------------------------------------------------------
    def reflect(self, question, result):
        decision = result["decision"]
        observations = []

        for item in result.get("self_knowledge") or []:
            information = item.get("information") if isinstance(item, dict) else item
            text = self._format_information(information)
            if text:
                observations.append(text)
        for memory in result.get("related_memories") or []:
            content = memory.get("content") if isinstance(memory, dict) else memory
            if content:
                observations.append(str(content))

        if not observations:
            observations.append("No stored knowledge or memory directly supports this message.")

        record = {
            "trigger": decision["reason"],
            "observations": observations[:5],
            "open_questions": list(decision.get("missing_information", [])),
            "authorized_language": bool(decision.get("language_needed")),
            "created_at": datetime.now().isoformat(),
        }
        # Internal thoughts stay in this transient session list.
        # They are never written to memory files.
        self.internal_reflections.append(record)
        self.internal_reflections = self.internal_reflections[-50:]
        result["reflection"] = record
        return record

    # ------------------------------------------------------------------
    # Language support
    # ------------------------------------------------------------------
    def build_evidence(self, result):
        evidence = {
            "self_knowledge": result.get("self_knowledge", []),
            "related_memories": result.get("related_memories", []),
            "question": result.get("question", ""),
            "conversation": self.context.get_history()[-6:],
        }
        if result.get("investigation"):
            evidence["investigation"] = result["investigation"]
        if result.get("reflection"):
            evidence["reflection"] = result["reflection"]
        return evidence

    def _facts(self, result):
        facts = []
        for item in result.get("self_knowledge") or []:
            information = item.get("information") if isinstance(item, dict) else item
            text = self._format_information(information).strip()
            if text:
                facts.append(text)
        for memory in result.get("related_memories") or []:
            content = memory.get("content") if isinstance(memory, dict) else memory
            if content and str(content).strip():
                facts.append(str(content).strip())
        investigation = result.get("investigation") or {}
        for finding in investigation.get("findings", []):
            content = finding.get("content") if isinstance(finding, dict) else finding
            if content and str(content).strip():
                facts.append(str(content).strip())

        unique = []
        for fact in facts:
            if fact not in unique:
                unique.append(fact)
        return unique

    def _fallback_question(self, decision):
        signals = decision.get("signals", {})
        if signals.get("ambiguous_reference"):
            return "What do you mean by that? Please name what the message refers to."
        if signals.get("recall_request"):
            return (
                "What would you like me to recall? "
                "I do not have an earlier user message in this conversation."
            )
        if signals.get("short_fragment"):
            return "Could you say more about what you mean?"
        if signals.get("clarify_request"):
            return "Which earlier message should I clarify?"
        if signals.get("user_specific"):
            return "Could you tell me the information that is missing?"
        return "Could you give more detail about what you are asking?"

    def fallback_response(self, question, result, action, decision):
        if action == "RESPOND":
            facts = self._facts(result)
            if facts:
                return "The information I can verify is: " + " ".join(facts[:4])
            return (
                "I couldn't produce a sufficiently reliable answer "
                "from the information currently available to me."
            )

        if action == "REFLECT":
            record = result.get("reflection") or {}
            observations = record.get("observations") or []
            if observations:
                return (
                    "I have considered this. My available information says: "
                    + " ".join(observations[:3])
                )
            return "I have considered this. I do not have enough evidence to settle it."

        if action == "ASK":
            return self._fallback_question(decision)

        if action == "INVESTIGATE":
            investigation = result.get("investigation") or {}
            findings = investigation.get("findings") or []
            sources = investigation.get("sources_checked") or []
            source_text = ", ".join(sources) if sources else "my available sources"
            if findings:
                contents = [
                    str(f.get("content") if isinstance(f, dict) else f)
                    for f in findings[:4]
                ]
                return f"I checked {source_text}. I found: " + " ".join(contents)
            return (
                f"I checked {source_text}. I could not find information about that "
                "in my available knowledge, memories or conversation context."
            )

        return None

    def generate_response(self, question, result):
        decision = result["decision"]
        action = decision["action"]
        evidence = self.build_evidence(result)

        # SILENCE and internal-only REFLECT never call the language model.
        if not decision.get("language_needed"):
            evaluation = self.communication.evaluate(
                decision, None, evidence=evidence
            )
            result["language_evaluation"] = evaluation
            result["response_source"] = "none"
            return None

        normalized = question.casefold().strip()
        greetings = {
            "hi", "hello", "hey", "hello there", "hello athena", "hi athena",
            "good morning", "good afternoon", "good evening",
        }

        if action == "RESPOND" and normalized in greetings:
            candidate = "Hello. I am ready to talk."
            evaluation = self.communication.evaluate(
                decision, candidate, evidence=evidence
            )
            result["language_evaluation"] = evaluation
            if evaluation["accepted"]:
                result["response_source"] = "deterministic"
                return candidate

        recall_phrases = (
            "what did i just tell you",
            "what did i say",
            "remember what i just told you",
            "what was my last message",
        )
        history = self.context.get_history()

        if action == "RESPOND" and any(p in normalized for p in recall_phrases):
            earlier = [
                t["content"] for t in history[:-1]
                if t.get("role") == "user"
            ]
            if earlier:
                candidate = "Your previous message was: " + earlier[-1]
                evaluation = self.communication.evaluate(
                    decision, candidate, evidence=evidence
                )
                result["language_evaluation"] = evaluation
                if evaluation["accepted"]:
                    result["response_source"] = "deterministic"
                    return candidate

        directives = {
            "RESPOND": (
                "Give a direct answer or meaningful contribution. Use only the supplied "
                "evidence and conversation. Do not ask questions. Do not invent facts."
            ),
            "REFLECT": (
                "Express a considered reflection. Separate observations from uncertainty. "
                "Do not ask questions and do not claim facts that evidence does not support."
            ),
            "ASK": (
                "Ask exactly one focused question about the missing information. "
                "Do not give an answer."
            ),
            "INVESTIGATE": (
                "Report honestly what the investigation found and what remains missing. "
                "Do not ask the user questions."
            ),
        }
        directive = directives.get(action, "Follow the authoritative action.")
        execution_context = {}
        if result.get("reflection"):
            execution_context["reflection"] = result["reflection"]
        if result.get("investigation"):
            execution_context["investigation"] = result["investigation"]

        system = (
            "You are ATHENA's language-generation component, not her decision-maker. "
            "The Python decision architecture selected the communication action below. "
            "This decision is authoritative. You must obey it and must not change it. "
            "Never invent memories, capabilities, facts or experiences. "
            f"AUTHORITATIVE ACTION: {action}\n"
            f"REASON: {decision['reason']}\n"
            f"REQUIRED BEHAVIOUR: {directive}\n"
            f"EXPRESSION STYLE: {decision.get('expression_style', 'neutral')}\n"
            f"DECISION: {json.dumps(decision, ensure_ascii=False)}\n"
            f"EVIDENCE: {json.dumps(evidence, ensure_ascii=False)}\n"
            f"EXECUTION CONTEXT: {json.dumps(execution_context, ensure_ascii=False)}"
        )

        messages = []
        for turn in history[-8:]:
            role = "assistant" if turn["role"] == "athena" else "user"
            messages.append({"role": role, "content": turn["content"]})
        if not (
            history
            and history[-1].get("role") == "user"
            and history[-1].get("content") == question
        ):
            messages.append({"role": "user", "content": question})

        output = None
        error = None
        try:
            output = self.core.language.generate(
                messages,
                system_prompt=system,
                max_tokens=160,
                context_size=2048
            )
        except Exception as exc:
            error = str(exc)
            result["language_error"] = error

        evaluation = self.communication.evaluate(
            decision,
            output,
            evidence=evidence,
            generation_error=error,
        )
        result["language_evaluation"] = evaluation

        if evaluation["accepted"] and output and output.strip():
            result["response_source"] = "language_model"
            return output.strip()

        result["response_source"] = "fallback"
        result["fallback_used"] = True
        return self.fallback_response(question, result, action, decision)

    def process(self, question):
        if not question or not question.strip():
            return None

        question = question.strip()
        previous_topic = self.context.get_topic()

        self_knowledge = self.retrieval.retrieve(question)
        memories = self.retrieve_memories(question)
        tokens = self.retrieval.normalize(question)

        if "memory" in tokens and previous_topic == "capabilities":
            self_knowledge = [
                {
                    "section": "capabilities.memory_storage",
                    "information": self.retrieval.model.query(
                        "capabilities.memory_storage"
                    )
                },
                {
                    "section": "architecture.memory_modules",
                    "information": self.retrieval.model.query(
                        "architecture.memory_modules"
                    )
                }
            ]

        topic = (
            self_knowledge[0]["section"].split(".")[0]
            if self_knowledge else previous_topic
        )

        plan = self.communication.plan(
            question,
            self.context.get_history(),
            self_knowledge,
            memories
        )

        experience = self.experience.process(question, source="user")
        self.context.add("user", question, topic=topic)

        validation = self.communication.validate_decision(plan)

        result = {
            "question": question,
            "communication_plan": plan,
            "decision": plan,
            "decision_valid": validation["valid"],
            "decision_issues": validation["issues"],
            "self_knowledge": self_knowledge,
            "related_memories": memories,
            "memory_evaluation": experience["evaluation"],
            "memory_stored": experience["memory_id"] is not None,
            "topic": topic
        }

        action = plan["action"]
        if action == "INVESTIGATE":
            self.investigate(question, result)
        elif action == "REFLECT":
            self.reflect(question, result)

        result["response"] = self.generate_response(question, result)

        evaluation = result.get("language_evaluation") or {}
        accepted = bool(evaluation.get("accepted"))
        language_failed = bool(result.get("language_error")) or (
            bool(plan.get("language_needed")) and not accepted
        )
        if hasattr(self.state, "record_outcome"):
            self.state.record_outcome(
                action=action,
                grounded=accepted,
                language_failed=language_failed,
                language_generated=bool(plan.get("language_needed")),
            )

        if result["response"]:
            self.record_response(result["response"], topic)

        return result

    def record_response(self, response, topic=None):
        if response and response.strip():
            self.context.add("athena", response.strip(), topic)


if __name__ == "__main__":
    session = CognitiveSession()
    print("ATHENA is ready. Type 'exit' to close.\n")

    while True:
        try:
            question = input("You: ").strip()

            if question.casefold() in ("exit", "quit"):
                print("Session ended.")
                break

            if not question:
                continue

            result = session.process(question)

            if result and result["response"]:
                print("ATHENA:", result["response"])
            elif result:
                action = result.get("decision", {}).get("action")
                if action == "REFLECT":
                    print("ATHENA: [reflected internally; no spoken response]")

        except KeyboardInterrupt:
            print("\nSession interrupted.")
            break
        except Exception as error:
            print("ATHENA encountered an error:", error)
